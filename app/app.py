import os
import json
import base64
import zlib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.signal import wiener
from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import structural_similarity as ssim

st.set_page_config(
    page_title="Segmentasi dan Ekstraksi Fitur Lesi Melanoma",
    layout="wide"
)

# =====================================================================
# 1. FUNGSI PEMBACA GROUND TRUTH (FORMAT JSON DATASETNINJA & PNG)
# =====================================================================

def parse_supervisely_json(data, target_shape=(256, 256)):
    """Mengubah objek polygon/bitmap Supervisely JSON menjadi binary mask"""
    h = data["size"]["height"]
    w = data["size"]["width"]
    mask = np.zeros((h, w), dtype=np.uint8)

    for obj in data.get("objects", []):
        geom_type = obj.get("geometryType")
        if geom_type == "polygon":
            pts = np.array(obj["points"]["exterior"], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        elif geom_type == "bitmap":
            z_data = base64.b64decode(obj["bitmap"]["data"])
            png_bytes = zlib.decompress(z_data)
            nparr = np.frombuffer(png_bytes, np.uint8)
            bmp = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if bmp is not None:
                alpha = bmp[:, :, 3] if (len(bmp.shape) == 3 and bmp.shape[2] == 4) else (
                    bmp[:, :, 0] if len(bmp.shape) == 3 else bmp
                )
                ox, oy = obj["bitmap"]["origin"]
                bh, bw = alpha.shape
                mask[oy:oy+bh, ox:ox+bw] = np.maximum(
                    mask[oy:oy+bh, ox:ox+bw],
                    (alpha > 0).astype(np.uint8) * 255
                )

    return cv2.resize(mask, target_shape, interpolation=cv2.INTER_NEAREST)

# =====================================================================
# 2. PIPELINE PENGOLAHAN CITRA KLASIK (L*a*b*, PCA, WIENER, THRESH, SOBEL, GLCM)
# =====================================================================

def apply_pca_lab(rgb_img):
    """Konversi RGB ke CIE L*a*b* dan ekstraksi Principal Component 1 (PC1)"""
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w, _ = lab.shape
    reshaped = lab.reshape(-1, 3)

    centered = reshaped - np.mean(reshaped, axis=0)
    cov = np.cov(centered, rowvar=False)
    eig_vals, eig_vecs = np.linalg.eigh(cov)

    pc1_vec = eig_vecs[:, np.argmax(eig_vals)]
    pc1 = np.dot(centered, pc1_vec).reshape(h, w)
    pc1_norm = cv2.normalize(pc1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Polarity check: pastikan objek lesi (tengah) bernilai intensitas lebih rendah (gelap) daripada tepi kulit
    border_mean = np.mean([pc1_norm[0, :], pc1_norm[-1, :], pc1_norm[:, 0], pc1_norm[:, -1]])
    center_mean = np.mean(pc1_norm[h//4:3*h//4, w//4:3*w//4])
    if center_mean > border_mean:
        pc1_norm = 255 - pc1_norm

    return pc1_norm

def apply_wiener(gray_img, kernel_size=3):
    """Denoising adaptif lokal menggunakan Wiener Filter 3x3"""
    filtered = wiener(gray_img.astype(np.float64), (kernel_size, kernel_size))
    filtered = np.nan_to_num(filtered, nan=0.0)
    return np.clip(filtered, 0, 255).astype(np.uint8)

def segment_lesion(gray_img, method="Adaptive", block_size=75, c_val=8):
    """Segmentasi biner + pembersihan morfologi dan pemilihan kontur utama"""
    if method == "Adaptive":
        if block_size % 2 == 0:
            block_size += 1
        raw_mask = cv2.adaptiveThreshold(
            gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block_size, c_val
        )
        thresh_val = None
    else:
        thresh_val, raw_mask = cv2.threshold(
            gray_img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(opened)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    return clean_mask, thresh_val

def extract_features(gray_img, mask):
    """Ekstraksi 10 Fitur Gradien Sobel + 4 Fitur Tekstur GLCM dalam ROI"""
    # Hitung Sobel pada citra utuh sebelum masking (mencegah artefak gradien di batas ROI)
    gx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.degrees(np.arctan2(gy, gx)) % 180

    roi_bool = mask > 0
    if np.sum(roi_bool) == 0:
        roi_bool = np.ones_like(mask, dtype=bool)

    mag_roi = mag[roi_bool]
    gx_roi = np.abs(gx[roi_bool])
    gy_roi = np.abs(gy[roi_bool])
    angle_roi = angle[roi_bool]

    sobel_feats = {
        "Sobel_Mag_Mean": float(np.mean(mag_roi)),
        "Sobel_Mag_Std": float(np.std(mag_roi)),
        "Sobel_Mag_Max": float(np.max(mag_roi)),
        "Sobel_Mag_Median": float(np.median(mag_roi)),
        "Sobel_Gx_Mean": float(np.mean(gx_roi)),
        "Sobel_Gx_Std": float(np.std(gx_roi)),
        "Sobel_Gy_Mean": float(np.mean(gy_roi)),
        "Sobel_Gy_Std": float(np.std(gy_roi)),
        "Sobel_Angle_Mean": float(np.mean(angle_roi)),
        "Sobel_Angle_Std": float(np.std(angle_roi)),
    }

    # Kuantisasi GLCM 32 level (0-30 untuk piksel ROI, level 31 khusus luar ROI agar bisa diabaikan)
    quantized = (gray_img // 8).clip(0, 30).astype(np.uint8)
    quantized[~roi_bool] = 31

    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm_full = graycomatrix(quantized, distances=[1], angles=angles, levels=32, symmetric=True, normed=False)

    # Potong indeks 31 sehingga pasangan yang keluar dari ROI diabaikan sepenuhnya
    glcm_roi = glcm_full[:31, :31, :, :].astype(np.float64)
    total_pairs = np.sum(glcm_roi, axis=(0, 1), keepdims=True)
    total_pairs[total_pairs == 0] = 1
    glcm_norm = glcm_roi / total_pairs

    glcm_feats = {
        "GLCM_Contrast": float(np.mean(graycoprops(glcm_norm, 'contrast'))),
        "GLCM_Correlation": float(np.mean(graycoprops(glcm_norm, 'correlation'))),
        "GLCM_Energy": float(np.mean(graycoprops(glcm_norm, 'energy'))),
        "GLCM_Homogeneity": float(np.mean(graycoprops(glcm_norm, 'homogeneity'))),
    }

    return {**sobel_feats, **glcm_feats}, mag

def evaluate_segmentation(pred_mask, gt_mask):
    """Menghitung Segmentation Error Rate = (FP + FN) / Total Piksel serta peta galat visual"""
    pred = (pred_mask > 127).astype(np.uint8)
    gt = (gt_mask > 127).astype(np.uint8)

    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    total = gt.size

    error_rate = ((fp + fn) / total) * 100.0
    iou = (tp / (tp + fp + fn) * 100.0) if (tp + fp + fn) > 0 else 0.0

    # Peta galat warna (Hijau = TP, Merah = FP, Biru = FN)
    err_map = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    err_map[(pred == 1) & (gt == 1)] = [16, 185, 129]   # TP: Hijau
    err_map[(pred == 1) & (gt == 0)] = [239, 68, 68]    # FP: Merah
    err_map[(pred == 0) & (gt == 1)] = [59, 130, 246]   # FN: Biru

    return error_rate, iou, err_map

def evaluate_ssim_noise(clean_gray, sigma=15):
    """Evaluasi full-reference SSIM dengan menambahkan Gaussian noise sintetis"""
    rng = np.random.default_rng(42)
    noise = rng.normal(0, sigma, clean_gray.shape)
    noisy = np.clip(clean_gray.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    denoised = apply_wiener(noisy, kernel_size=3)
    return ssim(clean_gray, noisy), ssim(clean_gray, denoised), noisy, denoised

# =====================================================================
# 3. ANTARMUKA PENGGUNA (GUI STREAMLIT)
# =====================================================================

st.title("Segmentasi dan Ekstraksi Fitur Lesi Melanoma")
st.caption("Andra Braputra Akbar Saleh (2310817210001) | Pengolahan Citra Digital, Universitas Lambung Mangkurat")

# Konfigurasi metode
with st.sidebar:
    st.header("Pengaturan Metode")
    seg_method = st.selectbox("Metode thresholding", ["Adaptive", "Otsu"])
    block_size = st.slider("Ukuran blok adaptive", 15, 151, 75, step=2)
    c_val = st.slider("Konstanta C", -10, 30, 8)
    noise_sigma = st.slider("Simpangan baku noise untuk SSIM", 5, 50, 15)

st.subheader("Data masukan")
st.caption("Unggah satu citra dermoskopi dan mask anotasinya. Keduanya diubah ke ukuran 256 x 256 piksel.")
c_up1, c_up2 = st.columns(2)
up_img = c_up1.file_uploader("Citra dermoskopi (JPG, JPEG, atau PNG)", type=["jpg", "jpeg", "png"])
up_gt = c_up2.file_uploader("Mask anotasi (JSON Supervisely atau PNG)", type=["json", "png"])

rgb = None
gt_resized = None
selected_name = up_img.name if up_img is not None else "sample.jpg"

if up_img is not None:
    bgr = cv2.imdecode(np.frombuffer(up_img.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Citra tidak dapat dibaca. Periksa file lalu unggah kembali.")
    else:
        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)

if up_gt is not None:
    if up_gt.name.lower().endswith(".json"):
        gt_resized = parse_supervisely_json(json.loads(up_gt.getvalue()), (256, 256))
    else:
        gt_raw = cv2.imdecode(
            np.frombuffer(up_gt.getvalue(), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE
        )
        if gt_raw is None:
            st.error("Mask PNG tidak dapat dibaca. Periksa file lalu unggah kembali.")
        else:
            gt_resized = cv2.resize(gt_raw, (256, 256), interpolation=cv2.INTER_NEAREST)

if rgb is None or gt_resized is None:
    st.info("Unggah citra dan mask anotasi untuk memulai pemrosesan.")
else:
        # Eksekusi 3 skenario
        gray_std = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pca_img = apply_pca_lab(rgb)
        wiener_img = apply_wiener(pca_img, kernel_size=3)

        mask_a, _ = segment_lesion(gray_std, seg_method, block_size, c_val)
        mask_b, _ = segment_lesion(pca_img, seg_method, block_size, c_val)
        mask_c, otsu_t = segment_lesion(wiener_img, seg_method, block_size, c_val)

        features, sobel_mag = extract_features(wiener_img, mask_c)

        # Overlay kontur hasil segmentasi vs ground truth
        overlay = rgb.copy()
        cnt_pred, _ = cv2.findContours(mask_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnt_pred, -1, (0, 255, 0), 2)  # Hijau = Prediksi
        cnt_gt, _ = cv2.findContours(gt_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnt_gt, -1, (255, 255, 0), 2)  # Kuning = Ground Truth

        st.subheader("Tahapan pemrosesan")
        sobel_vis = cv2.normalize(sobel_mag * (mask_c > 0), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cols = st.columns(6)
        stages = [
            (rgb, "Citra RGB"),
            (pca_img, "PC1 dari L*a*b*"),
            (wiener_img, "Hasil Wiener 3 x 3"),
            (mask_c, "Mask segmentasi"),
            (sobel_vis, "Magnitudo Sobel pada ROI"),
            (overlay, "Kontur hasil dan ground truth")
        ]
        for col, (im, cap) in zip(cols, stages):
            col.image(im, caption=cap, use_container_width=True)

        # Grafik Histogram & Evaluasi SSIM
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Histogram intensitas dan SSIM")
            fig, ax = plt.subplots(figsize=(6, 2.5))
            ax.hist(wiener_img.ravel(), bins=64, color="#0d9488", alpha=0.85)
            if otsu_t is not None:
                ax.axvline(otsu_t, color="red", linestyle="--", label=f"Ambang Otsu T={otsu_t:.0f}")
                ax.legend()
            ax.set_title("Distribusi Intensitas Setelah Wiener Filter 3×3", fontsize=9)
            ax.set_xlabel("Nilai Piksel (0–255)", fontsize=8)
            ax.set_ylabel("Jumlah Piksel", fontsize=8)
            st.pyplot(fig)

            ssim_bef, ssim_aft, _, _ = evaluate_ssim_noise(pca_img, noise_sigma)
            m1, m2 = st.columns(2)
            m1.metric("SSIM sebelum Wiener", f"{ssim_bef:.4f}")
            m2.metric("SSIM setelah Wiener", f"{ssim_aft:.4f}", delta=f"{ssim_aft - ssim_bef:+.4f}")

        with col_right:
            st.subheader("Evaluasi segmentasi")
            err_a, iou_a, _ = evaluate_segmentation(mask_a, gt_resized)
            err_b, iou_b, _ = evaluate_segmentation(mask_b, gt_resized)
            err_c, iou_c, err_map_c = evaluate_segmentation(mask_c, gt_resized)

            df_scen = pd.DataFrame({
                "Skenario": [
                    "A: Grayscale Biasa",
                    "B: L*a*b* + PCA",
                    "C: L*a*b* + PCA + Wiener"
                ],
                "Error rate (%)": [err_a, err_b, err_c],
                "IoU (%)": [iou_a, iou_b, iou_c]
            })
            st.dataframe(
                df_scen.style.format({"Error rate (%)": "{:.2f}%", "IoU (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True
            )

            c_gt1, c_gt2 = st.columns(2)
            c_gt1.image(gt_resized, caption="Mask anotasi", width=180)
            c_gt2.image(err_map_c, caption="Peta galat (hijau: TP, merah: FP, biru: FN)", width=180)

        st.subheader("Fitur Sobel dan GLCM")
        df_feat = pd.DataFrame([{"Filename": selected_name, **features}])
        st.dataframe(df_feat.style.format({k: "{:.4f}" for k in features}), use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh fitur sebagai CSV",
            data=df_feat.to_csv(index=False).encode("utf-8"),
            file_name=f"fitur_{os.path.splitext(selected_name)[0]}.csv",
            mime="text/csv"
        )