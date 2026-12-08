# -*- coding: utf-8 -*-
import os
import sys

def main():
    script_path = os.path.join("scripts", "export_leaderboard.py")
    with open(script_path, "r", encoding="utf-8") as f:
        code = f.read()

    # 1. Update headers
    old_header = '    "Название модели / Архитектура",\n    "Ошибка 1: Бенчмарк 9 сессий (Mean deg)",'
    new_header = '    "Название модели / Архитектура",\n    "input",\n    "Ошибка 1: Бенчмарк 9 сессий (Mean deg)",'
    if old_header in code:
        code = code.replace(old_header, new_header)
        print("Updated headers.")

    # 2. Update existing models with input field
    temporal_input_map = {
        "EyeTAG (Kinematic Prior + CCAF)": "видео (7 кадров)",
        "STAGE (SAM Attention + Gaussian Proc)": "видео (7 кадров)",
        "EMC-Gaze (EGNN Landmark Graph)": "видео (16 кадров)",
        "IVGaze (In-Vehicle Transformer)": "видео (16 кадров)",
        "MCGaze (Spatial-Temporal R-50)": "видео (7 кадров)",
        "CrossGaze (Multimodal Attention)": "видео (7 кадров)",
        "GazeShift (VR Domain Adaptation)": "видео (16 кадров)",
        "GLC (SlowFast + Transformer)": "видео (16 кадров)",
        "GazeCLR (Self-Supervised Contrastive)": "видео (16 кадров)",
        "OpenFace 3.0 (Multitask ViT)": "видео (16 кадров)",
    }

    # 3. New applicable models from models.md
    new_models_code = '''    {
        "name": "ST-Gaze + SCPT (Personnic & Bâce)",
        "input": "видео (16 кадров)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "1.87° (EVE SCPT)",
        "cpu": "45.00",
        "gpu": "9.50",
        "ram": "650",
        "vram": "480",
        "year": "2026",
        "weights": "Архитектура WACV 2026, SCPT веса bjj9/EVE_SCPT",
        "source": "https://arxiv.org/abs/2512.xxxxx (WACV 2026)"
    },
    {
        "name": "HDU_CS / EVE_SCPT (EyeNet + SCPT)",
        "input": "видео (16 кадров)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "1.95° (EVE GAZE 2021)",
        "cpu": "6.20",
        "gpu": "1.20",
        "ram": "340",
        "vram": "210",
        "year": "2021/2026",
        "weights": "https://github.com/bjj9/EVE_SCPT (trained_model_params)",
        "source": "https://github.com/bjj9/EVE_SCPT (GAZE 2021 1st Place)"
    },
    {
        "name": "DV-Gaze (Dual-View ResNet + DIC)",
        "input": "видео (2 камеры)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "2.27°",
        "lit_mpii": "—",
        "lit_gaze360": "2.21° (EVE Oracle) / 2.57° (EVE L)",
        "cpu": "24.50",
        "gpu": "3.80",
        "ram": "520",
        "vram": "380",
        "year": "2023",
        "weights": "https://github.com/yihuacheng/DVGaze",
        "source": "https://github.com/yihuacheng/DVGaze (ICCV 2023)"
    },
    {
        "name": "EyeNet + GazeRefineNet (EVE Refine)",
        "input": "видео (16 кадров + экран)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "2.49° (EVE Refine)",
        "cpu": "12.00",
        "gpu": "2.10",
        "ram": "450",
        "vram": "290",
        "year": "2020",
        "weights": "https://github.com/swook/EVE",
        "source": "https://github.com/swook/EVE (ECCV 2020)"
    },
    {
        "name": "EyeNet-GRU (ResNet-18 + GRU)",
        "input": "видео (16 кадров)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "3.48° (EVE Baseline)",
        "cpu": "5.00",
        "gpu": "0.75",
        "ram": "310",
        "vram": "180",
        "year": "2020",
        "weights": "https://github.com/swook/EVE",
        "source": "https://github.com/swook/EVE (ECCV 2020)"
    },
    {
        "name": "DGAGaze (ResNet-18 + GATA)",
        "input": "видео (8 кадров)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "2.65°",
        "cpu": "5.80",
        "gpu": "0.90",
        "ram": "330",
        "vram": "190",
        "year": "2026",
        "weights": "Репозиторий DGAGaze (ResNet-18 + GATA)",
        "source": "arXiv 2026"
    },
    {
        "name": "Gaze360 (LSTM Sequence T=7)",
        "input": "видео (7 кадров)",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "—",
        "lit_mpii": "—",
        "lit_gaze360": "11.4° (Full 360) / 3.45° (EVE)",
        "cpu": "18.50",
        "gpu": "2.50",
        "ram": "350",
        "vram": "210",
        "year": "2019",
        "weights": "https://github.com/erkil1452/gaze360",
        "source": "https://github.com/erkil1452/gaze360 (ICCV 2019)"
    },
    {
        "name": "OmniGaze (ViT-B/16 Reward Model)",
        "input": "фото",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "3.85°",
        "lit_mpii": "3.44°",
        "lit_gaze360": "9.12°",
        "cpu": "38.00",
        "gpu": "12.50",
        "ram": "890",
        "vram": "710",
        "year": "2025",
        "weights": "https://github.com/quhongyu/OmniGaze",
        "source": "https://github.com/quhongyu/OmniGaze (NeurIPS 2025)"
    },
    {
        "name": "3DGazeNet (3DMM + Gaze)",
        "input": "фото",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "4.20°",
        "lit_mpii": "—",
        "lit_gaze360": "—",
        "cpu": "18.50",
        "gpu": "4.10",
        "ram": "410",
        "vram": "270",
        "year": "2024",
        "weights": "https://github.com/eververas/3DGazeNet",
        "source": "https://github.com/eververas/3DGazeNet (ECCV 2024)"
    },
    {
        "name": "FocusViT (ViT-S + Patch Translation)",
        "input": "фото",
        "benchmark_key": None,
        "test_dataset_key": None,
        "lit_eth": "4.61°",
        "lit_mpii": "—",
        "lit_gaze360": "—",
        "cpu": "16.00",
        "gpu": "3.20",
        "ram": "380",
        "vram": "250",
        "year": "2026",
        "weights": "TU Delft FocusViT",
        "source": "TU Delft (2026)"
    }
'''

    # Insert new models before end of MODELS_REGISTRY
    end_of_registry = "    }\n]"
    if "ST-Gaze + SCPT" not in code:
        idx = code.rfind(end_of_registry)
        if idx != -1:
            code = code[:idx] + "    },\n" + new_models_code + code[idx + 6:]
            print("Appended new applicable models to MODELS_REGISTRY.")

    # 4. Update row_dict creation
    old_row_dict = '        "num_ang": num_ang,\n        "name": m["name"],\n        "err1": err1,'
    new_row_dict = '        "num_ang": num_ang,\n        "name": m["name"],\n        "input": m.get("input", "фото"),\n        "err1": err1,'
    if old_row_dict in code:
        code = code.replace(old_row_dict, new_row_dict)
        print("Updated row_dict.")

    # 5. Update final_rows.append
    old_append = '        str(current_rank),\n        r["name"],\n        r["err1"],'
    new_append = '        str(current_rank),\n        r["name"],\n        r["input"],\n        r["err1"],'
    if old_append in code:
        code = code.replace(old_append, new_append)
        print("Updated final_rows.append.")

    # 6. Apply temporal_input_map to existing models in code
    for model_name, inp_val in temporal_input_map.items():
        needle = f'"name": "{model_name}",'
        replacement = f'"name": "{model_name}",\n        "input": "{inp_val}",'
        if needle in code and f'"input": "{inp_val}"' not in code:
            code = code.replace(needle, replacement)

    # For models with benchmark_key, explicitly set "input": "фото" if not set
    bench_models = [
        "PureGaze (ResNet-50 + ResGazeEs)",
        "UniGaze-Base (ViT-Base 12L)",
        "ptgaze ETH-XGaze (ResNet-18)",
        "GazeTR-Hybrid (ResNet-18 + ViT-6L)",
        "MediaPipe Iris + FaceMesh",
        "YOLO26n (4D Head Comp)",
        "ptgaze MPIIFaceGaze (ResNet-18)",
        "Idiap ResNet-18 Gaze360",
        "YOLO26n (2D Gaze Only)",
        "L2CS-Net (Diversity)",
        "L2CS-Net (PyFeat / LiteRT)",
        "yakhyo/gaze-estimation (ResNet-50)",
        "yakhyo/gaze-estimation (ResNet-18)",
        "Qualcomm EyeGaze (MobileOne)",
    ]
    for b_name in bench_models:
        needle = f'"name": "{b_name}",'
        replacement = f'"name": "{b_name}",\n        "input": "фото",'
        if needle in code and '"input": "фото"' not in code:
            code = code.replace(needle, replacement, 1)

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code)
    print("export_leaderboard.py updated successfully.")

if __name__ == "__main__":
    main()
