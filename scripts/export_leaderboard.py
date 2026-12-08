"""Generate strictly verified local leaderboard CSV/TSV files with zero literature or estimated numbers."""

from __future__ import annotations

import csv
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

HEADERS = [
    "Ранг",
    "Название модели / Архитектура",
    "Применимость",
    "input",
    "Ошибка 1: Бенчмарк 9 сессий (Mean deg)",
    "Ошибка 2: Бенчмарк 9 сессий (Median deg)",
    "Ошибка 3: Бенчмарк 9 сессий (Экран px)",
    "Ошибка 4: Бенчмарк 9 сессий (Корреляция R2)",
    "Ошибка 5: Тестовый датасет (Mean deg)",
    "Ошибка 6: Тестовый датасет (Median deg)",
    "Ошибка 7: Тестовый датасет (Экран px)",
    "Ошибка 8: Тестовый датасет (Корреляция R2)",
    "Задержка CPU (мс)",
    "Задержка GPU (мс)",
    "Потребление RAM (МБ)",
    "Потребление VRAM (МБ)",
    "Год создания",
    "Место, где лежат веса",
    "Источник (HF / GitHub / ArXiv)",
]


def _read_single_csv_row(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows[-1]


def build_verified_table() -> tuple[list[list[str]], list[int]]:
    multi_df = pd.read_csv(ROOT / "mvp" / "experiments" / "multi_session_summary.csv").set_index("Model")
    test_df = pd.read_csv(ROOT / "mvp" / "experiments" / "test_dataset_summary.csv").set_index("Model")

    tier2_metrics = pd.read_csv(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_040056" / "tier2_test" / "metrics_summary.csv"
    ).set_index("model")
    tier2_speed = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261208_164832" / "model_forward_speed.csv"
    )
    yolo26n_summary = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_142036" / "tier1_yolo26n_160steps" / "test_summary_unique_central_context.csv"
    )
    yolo26n_speed = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_142036" / "tier1_yolo26n_160steps" / "model_forward_speed.csv"
    )
    yolo26s_summary = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_101748" / "tier1_yolo26s_80steps" / "test_summary_unique_central_context.csv"
    )
    yolo26s_speed = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_101748" / "tier1_yolo26s_80steps" / "model_forward_speed.csv"
    )
    convnext_summary = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_132727" / "tier1_convnext_tiny_80steps" / "full_test_audit_20261207_121813" / "test_summary_unique_central_context.csv"
    )
    convnext_speed = _read_single_csv_row(
        ROOT / "mvp" / "experiments" / "video_training_runs" / "20261206_132727" / "tier1_convnext_tiny_80steps" / "model_forward_speed.csv"
    )

    photo_meta = [
        ("puregaze", "PureGaze (ResNet-50 + ResGazeEs)", "gpu", "2022/2026", "https://huggingface.co/akgulburak/gaze-estimation-diversity/resolve/main/PureGaze/PureGaze_baseline_1.pt", "https://huggingface.co/akgulburak/gaze-estimation-diversity (AAAI 2022)"),
        ("unigaze", "UniGaze-Base (ViT-Base 12L)", "gpu", "2025", "https://huggingface.co/UniGaze/UniGaze-models/resolve/main/unigaze_b16_joint.safetensors", "https://huggingface.co/UniGaze/UniGaze-models (WACV 2025)"),
        ("ptgaze_eth_xgaze", "ptgaze ETH-XGaze (ResNet-18)", "gpu", "2026", "https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18/resolve/main/model.safetensors", "https://huggingface.co/hysts/ptgaze-eth-xgaze-resnet18 (GitHub: hysts/pytorch_mpiigaze_demo)"),
        ("gazetr", "GazeTR-Hybrid (ResNet-18 + ViT-6L)", "gpu", "2022/2026", "https://huggingface.co/akgulburak/gaze-estimation-diversity/resolve/main/GazeTR/GazeTR-baseline-1.pt", "https://github.com/yihuacheng/GazeTR (ICPR 2022)"),
        ("mediapipe", "MediaPipe Iris + FaceMesh", "cpu_only", "2020", "Встроен в Google MediaPipe бинарник", "https://github.com/google-ai-edge/mediapipe"),
        ("yolo26n_head_comp", "YOLO26n (4D Head Comp)", "gpu", "2026", "weights/yolo26n_gaze.pt (локальный)", "Локальный эксперимент Run 014 (CSPDarknet + 4D Polynomial Gain)"),
        ("ptgaze_mpiifacegaze", "ptgaze MPIIFaceGaze (ResNet-18)", "gpu", "2026", "https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple/resolve/main/model.safetensors", "https://huggingface.co/hysts/ptgaze-mpiifacegaze-resnet-simple"),
        ("idiap_resnet18", "Idiap ResNet-18 Gaze360", "gpu", "2026", "https://huggingface.co/Idiap/resnet18-gaze360/resolve/main/gaze360_resnet18.pt", "https://huggingface.co/Idiap/resnet18-gaze360"),
        ("yolo26n", "YOLO26n (2D Gaze Only)", "gpu", "2026", "weights/yolo26n_gaze.pt (локальный)", "Локальный эксперимент Run 014 (без 4D компенсации)"),
        ("l2cs_diversity", "L2CS-Net (Diversity)", "gpu", "2026", "https://huggingface.co/akgulburak/gaze-estimation-diversity/resolve/main/L2CS/L2CS-baseline-1.pt", "https://huggingface.co/akgulburak/gaze-estimation-diversity"),
        ("l2cs", "L2CS-Net (PyFeat / LiteRT)", "gpu", "2024/2026", "https://github.com/cosmicad/L2CS-Net/releases/download/v1.0/L2CSNet_gaze360.pkl", "https://github.com/cosmicad/L2CS-Net"),
        ("yakhyo_resnet50", "yakhyo/gaze-estimation (ResNet-50)", "gpu", "2024", "https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50.pt", "https://github.com/yakhyo/gaze-estimation"),
        ("yakhyo_resnet18", "yakhyo/gaze-estimation (ResNet-18)", "gpu", "2024", "https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet18.pt", "https://github.com/yakhyo/gaze-estimation"),
        ("qualcomm_eyegaze", "Qualcomm EyeGaze (MobileOne)", "cpu_ort", "2025", "https://huggingface.co/qualcomm/EyeGaze (ONNX)", "https://huggingface.co/qualcomm/EyeGaze"),
    ]

    rows: list[list[str]] = [HEADERS]
    rank = 1
    for key, name, dev_kind, year, wloc, src in photo_meta:
        mr = multi_df.loc[key]
        tr = test_df.loc[key]
        lat = f"{float(mr['Mean Latency (ms)']):.2f}"
        rows.append([
            str(rank), name, "да", "фото",
            str(mr["Mean AngErr (deg)"]), f"{float(mr['Median AngErr (deg)']):.2f}°",
            str(mr["Mean Err (px)"]), f"{float(mr['Mean R2']):.3f}",
            str(tr["Mean AngErr (deg)"]), f"{float(tr['Median AngErr (deg)']):.2f}°",
            f"{float(tr['Mean Err (px)']):.1f}", f"{float(tr['Mean R2']):.3f}",
            lat if dev_kind in ("cpu_only", "cpu_ort") else "",
            "—" if dev_kind == "cpu_only" else (lat if dev_kind == "gpu" else ""),
            "",
            "—" if dev_kind == "cpu_only" else "",
            year, wloc, src,
        ])
        rank += 1

    video_evals = [
        ("EyeNet-GRU (Tier 1, convnext_tiny + adapter)", "да", "видео (32 кадра)", "—", "—", "—", "—", f"{float(convnext_summary['mean_angular_error_deg']):.2f}°", f"{float(convnext_summary['median_angular_error_deg']):.2f}°", "—", f"{float(convnext_summary['r2_gaze_vector_mean']):.3f}", "", f"{float(convnext_speed['mean_ms_per_32_frame_window']):.2f}", "", f"{int(convnext_speed['peak_gpu_memory_bytes']) / (1024**2):.2f}", "2026", "mvp/experiments/video_training_runs/20261206_132727/tier1_convnext_tiny_80steps/latest_resume.pt", "Локальный эксперимент Tier 1 (ConvNeXt-Tiny + VideoTemporalAdapter)"),
        ("EyeNet-GRU (Tier 1, YOLO26s + adapter)", "да", "видео (32 кадра)", "—", "—", "—", "—", f"{float(yolo26s_summary['mean_angular_error_deg']):.2f}°", f"{float(yolo26s_summary['median_angular_error_deg']):.2f}°", "—", f"{float(yolo26s_summary['r2_gaze_vector_mean']):.3f}", "", f"{float(yolo26s_speed['mean_ms_per_32_frame_window']):.2f}", "", f"{int(yolo26s_speed['peak_gpu_memory_bytes']) / (1024**2):.2f}", "2026", "mvp/experiments/video_training_runs/20261206_101748/tier1_yolo26s_80steps/latest_resume.pt", "Локальный эксперимент Tier 1 (YOLO26s + VideoTemporalAdapter)"),
        ("EyeNet-GRU (Tier 1, YOLO26n + adapter)", "да", "видео (32 кадра)", "—", "—", "—", "—", f"{float(yolo26n_summary['mean_angular_error_deg']):.2f}°", f"{float(yolo26n_summary['median_angular_error_deg']):.2f}°", "—", f"{float(yolo26n_summary['r2_gaze_vector_mean']):.3f}", "", f"{float(yolo26n_speed['mean_ms_per_32_frame_window']):.2f}", "", f"{int(yolo26n_speed['peak_gpu_memory_bytes']) / (1024**2):.2f}", "2026", "mvp/experiments/video_training_runs/20261206_142036/tier1_yolo26n_160steps/latest_resume.pt", "Локальный эксперимент Tier 1 (YOLO26n + VideoTemporalAdapter)"),
        ("EyeNet-GRU (ResNet-18 + GRU)", "да", "видео (32 кадра)", "—", "—", "—", "—", f"{float(tier2_metrics.loc['EyeNet-GRU', 'mean_angular_error_deg']):.2f}°", f"{float(tier2_metrics.loc['EyeNet-GRU', 'median_angular_error_deg']):.2f}°", "—", f"{float(tier2_metrics.loc['EyeNet-GRU', 'r2_gaze_vector_mean']):.3f}", "", f"{float(tier2_metrics.loc['EyeNet-GRU', 'model_forward_mean_ms_per_window']):.2f}", "", f"{int(tier2_speed['peak_gpu_memory_bytes']) / (1024**2):.2f}", "2020", "mvp/models/weights/eve/eve_eyenet_GRU.pt", "https://github.com/swook/EVE"),
        ("ST-Gaze (без SCPT)", "да", "видео (32 кадра)", "", "", "", "", f"{float(tier2_metrics.loc['ST-Gaze', 'mean_angular_error_deg']):.2f}°", f"{float(tier2_metrics.loc['ST-Gaze', 'median_angular_error_deg']):.2f}°", "—", f"{float(tier2_metrics.loc['ST-Gaze', 'r2_gaze_vector_mean']):.3f}", "", f"{float(tier2_metrics.loc['ST-Gaze', 'model_forward_mean_ms_per_window']):.2f}", "", "", "2026", "mvp/third_party/st_gaze/weights/efficientnet_b3/best.pth", "https://u0172623.pages.gitlab.kuleuven.be/ST-Gaze/"),
    ]
    for item in video_evals:
        rows.append([str(rank), *item])
        rank += 1

    compat_unevaluated = [
        ("ST-Gaze + SCPT (Personnic & Bâce)", "да", "видео (16 кадров)", False, "2026", "Архитектура WACV 2026, SCPT веса bjj9/EVE_SCPT", "https://openaccess.thecvf.com/content/WACV2026/papers/Personnic_Learning_Spatio-temporal_Feature_Representations_for_Video-based_Gaze_Estimation_WACV_2026_paper.pdf"),
        ("FocusViT (ViT-S + Patch Translation)", "да", "фото", False, "2026", "Нет локальных весов", "TU Delft FocusViT"),
        ("EyeTAG (Kinematic Prior + CCAF)", "да", "видео (48 кадров)", False, "2026", "VGGFace2 backbone (peter8366/EyeTAG)", "https://github.com/peter8366/EyeTAG"),
        ("DGAGaze (ResNet-18 + GATA)", "да", "видео (8 кадров)", False, "2026", "Репозиторий DGAGaze (ResNet-18 + GATA)", "https://github.com/bobo5349016-stack/DGAGaze"),
        ("OpenFace 3.0 (Multitask ViT)", "да (покадровая оценка по кропу лица)", "видео (16 кадров)", False, "2025", "https://huggingface.co/nutPace/openface_weights", "https://github.com/CMU-MultiComp-Lab/OpenFace-3.0"),
        ("Differential Gaze — временная модель PRECOG", "да", "видео (16 кадров)", False, "2026", "Нет локальных весов", "https://arxiv.org/abs/2610.11036"),
        ("FE-NET (Ren et al.)", "да", "видео (16 кадров)", False, "2023", "Нет локальных весов", "https://doi.org/10.1109/ACCESS.2023.3317013"),
        ("STTDN (Static Transformer Temporal Differential Network)", "да", "видео (16 кадров)", False, "2023", "Нет локальных весов", "https://www.mdpi.com/2227-7390/11/3/686"),
        ("OmniGaze (ViT-B/16 Reward Model)", "да", "фото", False, "2025", "https://github.com/quhongyu/OmniGaze", "https://github.com/quhongyu/OmniGaze"),
        ("MAGE (6-DoF Multi-Decoder)", "да", "фото", False, "2025", "Открытый код (GitHub repo)", "https://arxiv.org/abs/2505.16384"),
        ("STAGE (SAM Attention + Gaussian Proc)", "да", "видео (7 кадров)", False, "2024", "https://drive.google.com/drive/folders/16re0UoAnmaqQcqjXSkQ8u63iz_Tm9fwd", "https://github.com/jswati31/stage"),
        ("MCGaze (Spatial-Temporal R-50)", "да", "видео (7 кадров)", False, "2024", "https://drive.google.com/file/d/1ru0xhuB5N9kwvN9XLvZMQvVSfOgtbxmq", "https://github.com/zgchen33/MCGaze"),
        ("IVGaze (In-Vehicle Transformer)", "да", "фото", False, "2024", "https://drive.google.com/file/d/1uc5OkwZJO-KfMSuFAW0Hl-JSwTrfPURq", "https://github.com/yihuacheng/IVGaze"),
        ("GazeCLR (Self-Supervised Contrastive)", "да", "фото", False, "2024", "https://drive.google.com/file/d/1qGwQnCLkxHitrj1QLhBGDVLfmvEYU0r1", "https://github.com/jswati31/gazeclr"),
        ("CrossGaze (Multimodal Attention)", "да", "фото", False, "2024", "https://huggingface.co/akgulburak/gaze-estimation-diversity/resolve/main/CrossGaze/pretrained-multimodal-crossatention_baseline_1.pth", "https://huggingface.co/akgulburak/gaze-estimation-diversity"),
        ("3DGazeNet (3DMM + Gaze)", "да", "фото", False, "2024", "https://github.com/eververas/3DGazeNet", "https://github.com/eververas/3DGazeNet"),
        ("DV-Gaze (Dual-View ResNet + DIC)", "да", "фото (2 кадра)", True, "2023", "https://github.com/yihuacheng/DVGaze", "https://github.com/yihuacheng/DVGaze"),
        ("HDU_CS / EVE_SCPT (EyeNet + SCPT)", "да", "видео (16 кадров)", False, "2021/2026", "https://github.com/bjj9/EVE_SCPT", "https://github.com/bjj9/EVE_SCPT"),
        ("FAZE (Few-Shot Meta MAML)", "да", "фото", False, "2019", "Открытые чекпоинты (GitHub repo)", "https://github.com/NVlabs/FAZE"),
    ]
    for name, app, inp, stereo_only, year, wloc, src in compat_unevaluated:
        e1_4 = ["—", "—", "—", "—"] if stereo_only else ["", "", "", ""]
        rows.append(["—", name, app, inp, *e1_4, "", "", "", "", "", "", "", "", year, wloc, src])

    incompatible = [
        ("GazeShift (VR Domain Adaptation)", "нет — вход: near-eye ИК-изображения VR-гарнитуры, не RGB-кропы веб-камер", "видео (16 кадров)", "2026", "https://drive.google.com/file/d/1U-txJpQUm7YTXd13n2lYXAQ8zkz3iieC", "https://github.com/gazeshift3/gazeshift"),
        ("Ghost-CBAM MobileNetV4", "нет — выход: дискретная классификация зон экрана (ASD), не 3D вектор взгляда", "фото", "2026", "https://huggingface.co/Jason-42195/asd-eye-tracking-models/resolve/main/mobilenetv4_small/best.pth", "https://huggingface.co/Jason-42195/asd-eye-tracking-models"),
        ("EMC-Gaze (EGNN Landmark Graph)", "нет — вход: 161 landmark-точка (без изображения); выход: экранная PoG после калибровки", "видео (16 кадров)", "2026", "Открытый код в репозитории проекта", "https://github.com/beeyuun/EMC-Gaze"),
        ("Gazelle-DINOv3 (HGNetV2 ONNX)", "нет — задача: тепловая карта объекта взгляда в сцене (AUC PoG), не кропы глаз пользователя", "фото", "2025", "https://github.com/PINTO0309/gazelle-dinov3/releases/download/weights/gazelle_hgnetv2_n_distill_1x3x640x640_1xNx4.onnx", "https://github.com/PINTO0309/gazelle-dinov3"),
        ("Gaze-LLE / Gazelle (DINOv2 ViT-B)", "нет — задача: тепловая карта объекта взгляда в сцене (AUC PoG), не кропы глаз пользователя", "фото", "2025", "https://github.com/fkryan/gazelle/releases/download/v1.0.0/gazelle_dinov2_vitb14.pt", "https://github.com/fkryan/gazelle"),
        ("ViT-Base Mobile Gaze", "нет — выход: дискретная классификация зон экрана телефона, не 3D вектор взгляда", "фото", "2024", "https://huggingface.co/wahidww/vit-base-patch16-224-finetuned-mobile-eye-tracking-dataset-v2/resolve/main/model.safetensors", "https://huggingface.co/wahidww/vit-base-patch16-224-finetuned-mobile-eye-tracking-dataset-v2"),
        ("GLC (SlowFast + Transformer)", "нет — вход: эгоцентрическое видео сцены (от первого лица), не кропы глаз пользователя", "видео (16 кадров)", "2024", "https://drive.google.com/file/d/15XVipU1CqoosyvPU1vfcG0w2LuLQecF1", "https://github.com/BolinLai/GLC"),
        ("EyeNet + GazeRefineNet (EVE Refine)", "нет — вход включает изображение экрана, выход экранная PoG вместо 3D направления взгляда", "видео (16 кадров)", "2020", "https://github.com/swook/EVE", "https://github.com/swook/EVE"),
        ("Gaze360 (LSTM Sequence T=7)", "нет — домен ~2 м (Gaze360), недостаточное разрешение глаз и иной протокол", "видео (7 кадров)", "2019", "https://github.com/erkil1452/gaze360", "https://github.com/erkil1452/gaze360"),
        ("ARGaze", "нет — вход: эгоцентрическое видео сцены от первого лица, без изображений глаз пользователя", "видео (16 кадров)", "2026", "Архитектура из статьи arXiv:2602.05132", "https://arxiv.org/abs/2602.05132"),
        ("iTracker (4-Stream CNN)", "нет — выход: 2D координаты (X, Y) на фиксированном экране iPhone/iPad, не 3D вектор взгляда", "фото", "2016", "Открытые весы Caffe / PyTorch", "https://github.com/CSAILVision/GazeCapture"),
    ]
    incompat_rows: list[int] = []
    for name, reason, inp, year, wloc, src in incompatible:
        rows.append(["—", name, reason, inp, "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", "—", year, wloc, src])
        incompat_rows.append(len(rows))

    return rows, incompat_rows


def main() -> None:
    rows, incompat_rows = build_verified_table()
    for folder in (ROOT / "docs", ROOT / "docs" / "benchmarks"):
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "leaderboard.csv").open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        with (folder / "leaderboard.tsv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerows(rows)
    print(f"Exported clean verified leaderboard ({len(rows) - 1} models, {len(incompat_rows)} incompatible, {len(HEADERS)} columns).")


if __name__ == "__main__":
    main()
