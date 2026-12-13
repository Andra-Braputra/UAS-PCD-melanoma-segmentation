import argparse
import base64
import json
import warnings
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import wiener
from scipy.stats import wilcoxon
from skimage.feature import graycomatrix, graycoprops
from skimage.metrics import structural_similarity as ssim


def parse_supervisely_json(data, target_shape=(256, 256)):
    h = data["size"]["height"]
    w = data["size"]["width"]
    mask = np.zeros((h, w), dtype=np.uint8)

    for obj in data.get("objects", []):
        geometry_type = obj.get("geometryType")
        if geometry_type == "polygon":
            pts = np.array(obj["points"]["exterior"], dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        elif geometry_type == "bitmap":
            png_bytes = zlib.decompress(base64.b64decode(obj["bitmap"]["data"]))
            bitmap = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
            if bitmap is not None:
                alpha = bitmap[:, :, 3] if len(bitmap.shape) == 3 and bitmap.shape[2] == 4 else (
                    bitmap[:, :, 0] if len(bitmap.shape) == 3 else bitmap
                )
                ox, oy = obj["bitmap"]["origin"]
                bh, bw = alpha.shape
                mask[oy:oy + bh, ox:ox + bw] = np.maximum(
                    mask[oy:oy + bh, ox:ox + bw],
                    (alpha > 0).astype(np.uint8) * 255
                )

    return cv2.resize(mask, target_shape, interpolation=cv2.INTER_NEAREST)


def apply_pca_lab(rgb_img):
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w, _ = lab.shape
    reshaped = lab.reshape(-1, 3)
    centered = reshaped - np.mean(reshaped, axis=0)
    cov = np.cov(centered, rowvar=False)
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    pc1_vec = eig_vecs[:, np.argmax(eig_vals)]
    pc1 = np.dot(centered, pc1_vec).reshape(h, w)
    pc1_norm = cv2.normalize(pc1, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    border_mean = np.mean([
        pc1_norm[0, :],
        pc1_norm[-1, :],
        pc1_norm[:, 0],
        pc1_norm[:, -1]
    ])
    center_mean = np.mean(pc1_norm[h // 4:3 * h // 4, w // 4:3 * w // 4])
    if center_mean > border_mean:
        pc1_norm = 255 - pc1_norm

    return pc1_norm


def apply_wiener(gray_img, kernel_size=3):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="divide by zero encountered",
            category=RuntimeWarning
        )
        warnings.filterwarnings(
            "ignore",
            message="invalid value encountered",
            category=RuntimeWarning
        )
        filtered = wiener(gray_img.astype(np.float64), (kernel_size, kernel_size))
    filtered = np.nan_to_num(filtered, nan=0.0)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def segment_lesion(gray_img, method="Adaptive", block_size=75, c_val=8):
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
    gx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    angle = np.degrees(np.arctan2(gy, gx)) % 180

    roi_bool = mask > 0
    if np.sum(roi_bool) == 0:
        roi_bool = np.ones_like(mask, dtype=bool)

    sobel_feats = {
        "Sobel_Mag_Mean": float(np.mean(mag[roi_bool])),
        "Sobel_Mag_Std": float(np.std(mag[roi_bool])),
        "Sobel_Mag_Max": float(np.max(mag[roi_bool])),
        "Sobel_Mag_Median": float(np.median(mag[roi_bool])),
        "Sobel_Gx_Mean": float(np.mean(np.abs(gx[roi_bool]))),
        "Sobel_Gx_Std": float(np.std(np.abs(gx[roi_bool]))),
        "Sobel_Gy_Mean": float(np.mean(np.abs(gy[roi_bool]))),
        "Sobel_Gy_Std": float(np.std(np.abs(gy[roi_bool]))),
        "Sobel_Angle_Mean": float(np.mean(angle[roi_bool])),
        "Sobel_Angle_Std": float(np.std(angle[roi_bool]))
    }

    quantized = (gray_img // 8).clip(0, 30).astype(np.uint8)
    quantized[~roi_bool] = 31
    glcm_full = graycomatrix(
        quantized,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=False
    )
    glcm_roi = glcm_full[:31, :31, :, :].astype(np.float64)
    total_pairs = np.sum(glcm_roi, axis=(0, 1), keepdims=True)
    total_pairs[total_pairs == 0] = 1
    glcm_norm = glcm_roi / total_pairs

    glcm_feats = {
        "GLCM_Contrast": float(np.mean(graycoprops(glcm_norm, "contrast"))),
        "GLCM_Correlation": float(np.mean(graycoprops(glcm_norm, "correlation"))),
        "GLCM_Energy": float(np.mean(graycoprops(glcm_norm, "energy"))),
        "GLCM_Homogeneity": float(np.mean(graycoprops(glcm_norm, "homogeneity")))
    }
    return {**sobel_feats, **glcm_feats}, mag


def evaluate_segmentation(pred_mask, gt_mask):
    pred = (pred_mask > 127).astype(np.uint8)
    gt = (gt_mask > 127).astype(np.uint8)
    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    error_rate = ((fp + fn) / gt.size) * 100.0
    iou = (tp / (tp + fp + fn) * 100.0) if (tp + fp + fn) > 0 else 0.0

    err_map = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    err_map[(pred == 1) & (gt == 1)] = [16, 185, 129]
    err_map[(pred == 1) & (gt == 0)] = [239, 68, 68]
    err_map[(pred == 0) & (gt == 1)] = [59, 130, 246]
    return error_rate, iou, err_map


def evaluate_ssim_noise(clean_gray, sigma=15):
    rng = np.random.default_rng(42)
    noisy = np.clip(
        clean_gray.astype(np.float64) + rng.normal(0, sigma, clean_gray.shape),
        0,
        255
    ).astype(np.uint8)
    denoised = apply_wiener(noisy, kernel_size=3)
    return ssim(clean_gray, noisy), ssim(clean_gray, denoised)


def make_comparison_image(gray_img, pc1, wiener_img, masks, gt_mask):
    cell_width = 300
    cell_height = 256
    header_height = 58
    row_label_height = 30
    row_height = cell_height + row_label_height
    column_titles = ["Masukan segmentasi", "Mask prediksi", "Ground truth", "Peta galat"]
    scenarios = [
        ("Skenario A - Grayscale", gray_img, masks[0]),
        ("Skenario B - L*a*b* + PCA", pc1, masks[1]),
        ("Skenario C - PCA + Wiener 3x3", wiener_img, masks[2])
    ]
    canvas = np.ones(
        (header_height + len(scenarios) * row_height, 4 * cell_width, 3),
        dtype=np.uint8
    ) * 255

    for column, title in enumerate(column_titles):
        cv2.putText(
            canvas, title, (column * cell_width + 6, 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA
        )
    cv2.putText(
        canvas, "Peta galat: hijau = TP, merah = FP, biru = FN",
        (6, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA
    )

    for row, (scenario_title, input_img, mask_pred) in enumerate(scenarios):
        y = header_height + row * row_height
        cv2.putText(
            canvas, scenario_title, (6, y + 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA
        )
        input_rgb = cv2.cvtColor(input_img, cv2.COLOR_GRAY2RGB)
        mask_rgb = cv2.cvtColor(mask_pred, cv2.COLOR_GRAY2RGB)
        gt_rgb = cv2.cvtColor(gt_mask, cv2.COLOR_GRAY2RGB)
        _, _, err_map = evaluate_segmentation(mask_pred, gt_mask)
        images = [input_rgb, mask_rgb, gt_rgb, err_map]

        for column, image in enumerate(images):
            x = column * cell_width
            canvas[
                y + row_label_height:y + row_label_height + cell_height,
                x:x + cell_width
            ] = cv2.resize(
                image, (cell_width, cell_height), interpolation=cv2.INTER_NEAREST
            )

    return canvas


def compare_scenarios(df):
    scenario_columns = [
        ("A - Grayscale", "Error_A_Grayscale"),
        ("B - L*a*b* + PCA", "Error_B_Lab_PCA"),
        ("C - L*a*b* + PCA + Wiener 3x3", "Error_C_Lab_PCA_Wiener")
    ]
    scenario_rows = []
    for name, column in scenario_columns:
        values = df[column].to_numpy(dtype=np.float64)
        scenario_rows.append({
            "Skenario": name,
            "Jumlah citra": len(values),
            "Rata-rata error (%)": float(np.mean(values)),
            "Simpangan baku (%)": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        })

    pairwise_rows = []
    for left_index, (left_name, left_column) in enumerate(scenario_columns):
        for right_name, right_column in scenario_columns[left_index + 1:]:
            left = df[left_column].to_numpy(dtype=np.float64)
            right = df[right_column].to_numpy(dtype=np.float64)
            differences = left - right
            if np.allclose(differences, 0):
                statistic, p_value = 0.0, 1.0
            else:
                result = wilcoxon(left, right, alternative="two-sided")
                statistic, p_value = float(result.statistic), float(result.pvalue)
            pairwise_rows.append({
                "Perbandingan": f"{left_name} vs {right_name}",
                "Selisih rata-rata (kiri - kanan, %)": float(np.mean(differences)),
                "Statistik Wilcoxon": statistic,
                "p-value": p_value,
                "Signifikan (p < 0.05)": p_value < 0.05
            })

    return pd.DataFrame(scenario_rows), pd.DataFrame(pairwise_rows)


def process_folder(input_dir, output_dir, seg_method="Adaptive", block_size=75, c_val=8, noise_sigma=15):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    image_dir = input_dir / "img"
    annotation_dir = input_dir / "ann"
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        json_path = annotation_dir / f"{image_path.name}.json"
        if json_path.exists():
            pairs.append((image_path, json_path))

    records = []
    for image_path, json_path in pairs:
        bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
        with open(json_path, "r", encoding="utf-8") as f:
            gt_mask = parse_supervisely_json(json.load(f), (256, 256))

        gray_std = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pc1 = apply_pca_lab(rgb)
        wiener_img = apply_wiener(pc1, kernel_size=3)
        mask_a, _ = segment_lesion(gray_std, seg_method, block_size, c_val)
        mask_b, _ = segment_lesion(pc1, seg_method, block_size, c_val)
        mask_c, _ = segment_lesion(wiener_img, seg_method, block_size, c_val)

        ssim_before, ssim_after = evaluate_ssim_noise(pc1, noise_sigma)
        err_a, iou_a, _ = evaluate_segmentation(mask_a, gt_mask)
        err_b, iou_b, _ = evaluate_segmentation(mask_b, gt_mask)
        err_c, iou_c, _ = evaluate_segmentation(mask_c, gt_mask)
        features, _ = extract_features(wiener_img, mask_c)

        records.append({
            "Filename": image_path.name,
            "SSIM_Before_Wiener": ssim_before,
            "SSIM_After_Wiener": ssim_after,
            "Error_A_Grayscale": err_a,
            "IoU_A": iou_a,
            "Error_B_Lab_PCA": err_b,
            "IoU_B": iou_b,
            "Error_C_Lab_PCA_Wiener": err_c,
            "IoU_C": iou_c,
            **features
        })

    if not records:
        raise RuntimeError("Tidak ada pasangan citra dan anotasi JSON yang dapat diproses.")

    df = pd.DataFrame(records)
    csv_path = output_dir / "rekap_fitur_14_test.csv"
    df.to_csv(csv_path, index=False)
    scenario_table, wilcoxon_table = compare_scenarios(df)
    scenario_csv_path = output_dir / "perbandingan_skenario.csv"
    wilcoxon_csv_path = output_dir / "uji_wilcoxon_berpasangan.csv"
    scenario_table.to_csv(scenario_csv_path, index=False)
    wilcoxon_table.to_csv(wilcoxon_csv_path, index=False)

    sorted_best = df.sort_values("Error_C_Lab_PCA_Wiener", ascending=True)
    sorted_worst = df.sort_values("Error_C_Lab_PCA_Wiener", ascending=False)
    comparison_paths = []

    for label, selection in (("terbaik", sorted_best), ("terburuk", sorted_worst)):
        for rank, row in enumerate(selection.head(3).itertuples(index=False), start=1):
            image_path = image_dir / row.Filename
            json_path = annotation_dir / f"{row.Filename}.json"
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
            with open(json_path, "r", encoding="utf-8") as f:
                gt_mask = parse_supervisely_json(json.load(f), (256, 256))
            gray_std = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            pc1 = apply_pca_lab(rgb)
            wiener_img = apply_wiener(pc1, kernel_size=3)
            masks = [
                segment_lesion(gray_std, seg_method, block_size, c_val)[0],
                segment_lesion(pc1, seg_method, block_size, c_val)[0],
                segment_lesion(wiener_img, seg_method, block_size, c_val)[0]
            ]
            comparison = make_comparison_image(gray_std, pc1, wiener_img, masks, gt_mask)
            name = (
                f"komparasi_{label}_{rank}_{row.Filename}_"
                f"err{row.Error_C_Lab_PCA_Wiener:.1f}.png"
            )
            path = output_dir / name
            cv2.imwrite(str(path), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
            comparison_paths.append(path)

    scenario_lines = [
        "| Skenario | Jumlah citra | Rata-rata error (%) | Simpangan baku (%) |",
        "|---|---:|---:|---:|"
    ]
    for row in scenario_table.itertuples(index=False):
        scenario_lines.append(
            f"| {row.Skenario} | {row[1]} | {row[2]:.2f} | {row[3]:.2f} |"
        )
    wilcoxon_lines = [
        "| Perbandingan | Selisih rata-rata (kiri - kanan, poin %) | Statistik W | p-value | p < 0.05 |",
        "|---|---:|---:|---:|:---:|"
    ]
    for row in wilcoxon_table.itertuples(index=False):
        wilcoxon_lines.append(
            f"| {row.Perbandingan} | {row[1]:.3f} | {row[2]:.3f} | "
            f"{row[3]:.4g} | {'Ya' if row[4] else 'Tidak'} |"
        )
    delta_c_a = (
        scenario_table.loc[scenario_table["Skenario"] == "C - L*a*b* + PCA + Wiener 3x3", "Rata-rata error (%)"].iloc[0]
        - scenario_table.loc[scenario_table["Skenario"] == "A - Grayscale", "Rata-rata error (%)"].iloc[0]
    )
    ac_test = wilcoxon_table.loc[
        wilcoxon_table["Perbandingan"] == "A - Grayscale vs C - L*a*b* + PCA + Wiener 3x3"
    ].iloc[0]

    summary = (
        f"Jumlah total citra uji: {len(df)}\n"
        f"Rata-rata SSIM Sebelum Wiener: {df['SSIM_Before_Wiener'].mean():.4f}\n"
        f"Rata-rata SSIM Setelah Wiener 3x3: {df['SSIM_After_Wiener'].mean():.4f} "
        f"(delta +{df['SSIM_After_Wiener'].mean() - df['SSIM_Before_Wiener'].mean():.4f})\n"
        "\nPerbandingan segmentation error rate (simpangan baku sampel):\n"
        + "\n".join(scenario_lines)
        + "\n\nUji Wilcoxon berpasangan dua sisi (tanpa koreksi multipel):\n"
        + "\n".join(wilcoxon_lines)
        + f"\n\nPerubahan rata-rata error C - A: {delta_c_a:+.3f} poin persentase "
        f"(uji A vs C p={ac_test['p-value']:.4g}). "
        "Selisih negatif berarti error C lebih rendah.\n"
        f"Rata-rata IoU - Skenario C: {df['IoU_C'].mean():.2f}%\n"
        f"Rata-rata Sobel_Mag_Mean: {df['Sobel_Mag_Mean'].mean():.4f}\n"
        f"Rata-rata GLCM_Contrast: {df['GLCM_Contrast'].mean():.4f}\n"
    )
    summary_path = output_dir / "ringkasan_evaluasi.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(summary, end="")
    print(f"Selesai mengevaluasi {len(df)} citra dari folder test!")
    print(f"CSV fitur: {csv_path}")
    print(f"Tabel perbandingan skenario: {scenario_csv_path}")
    print(f"Hasil uji Wilcoxon: {wilcoxon_csv_path}")
    print(f"Ringkasan: {summary_path}")
    print("Gambar komparasi skenario (terbaik/terburuk):")
    for path in comparison_paths:
        print(f"- {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pemrosesan batch dataset citra lesi")
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--input", default=str(script_dir / "gambar melanoma"))
    parser.add_argument("--output", default=str(script_dir.parent / "output_uas"))
    parser.add_argument("--method", choices=["Adaptive", "Otsu"], default="Adaptive")
    parser.add_argument("--block-size", type=int, default=75)
    parser.add_argument("--c-val", type=int, default=8)
    parser.add_argument("--noise-sigma", type=int, default=15)
    args = parser.parse_args()

    process_folder(
        args.input,
        args.output,
        seg_method=args.method,
        block_size=args.block_size,
        c_val=args.c_val,
        noise_sigma=args.noise_sigma
    )