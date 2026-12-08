"""Read the Google model table and export every row whose input includes video."""

import csv
import io
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SHEET_ID = "1J4LHhZXiZYnBFjymL6ayOt2jAafnt4sISfhsUsNiKLo"
URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv"

# These names and source links are canonical model references; row numbers and
# exact input descriptions are read from the live sheet on each execution.
MODELS = {
    "ST-Gaze + SCPT (Personnic & Bâce)": (
        "ST-Gaze temporal eye+face features with SCPT personalization",
        "https://openaccess.thecvf.com/content/WACV2026/papers/Personnic_Learning_Spatio-temporal_Feature_Representations_for_Video-based_Gaze_Estimation_WACV_2026_paper.pdf",
    ),
    "GazeShift (VR Domain Adaptation)": (
        "16-frame near-eye IR video; unsupervised domain adaptation",
        "https://github.com/gazeshift3/gazeshift",
    ),
    "EyeTAG (Kinematic Prior + CCAF)": (
        "causal trajectory-aware Transformer; 48-frame author protocol",
        "https://github.com/peter8366/EyeTAG",
    ),
    "EMC-Gaze (EGNN Landmark Graph)": (
        "FaceMesh landmark graph and session calibration; sheet records 16 frames",
        "https://github.com/beeyuun/EMC-Gaze",
    ),
    "DGAGaze (ResNet-18 + GATA)": (
        "dual-stream differential attention and geometry-aware temporal alignment; 8 frames",
        "https://github.com/bobo5349016-stack/DGAGaze",
    ),
    "OpenFace 3.0 (Multitask ViT)": (
        "face-level multitask gaze model; sheet records 16 frames, official API is frame based",
        "https://github.com/CMU-MultiComp-Lab/OpenFace-3.0",
    ),
    "STAGE (SAM Attention + Gaussian Proc)": (
        "spatial attention, temporal features and Gaussian-process personalization; 7 frames",
        "https://github.com/jswati31/stage",
    ),
    "MCGaze (Spatial-Temporal R-50)": (
        "head/face/eye spatial-temporal model; 7 frames",
        "https://github.com/zgchen33/MCGaze",
    ),
    "GLC (SlowFast + Transformer)": (
        "SlowFast plus Transformer for egocentric gaze target localization; 16 frames",
        "https://github.com/BolinLai/GLC",
    ),
    "HDU_CS / EVE_SCPT (EyeNet + SCPT)": (
        "EyeNet with self-calibration and person-specific transform; 16 frames",
        "https://github.com/bjj9/EVE_SCPT",
    ),
    "EyeNet-GRU (ResNet-18 + GRU)": (
        "causal GRU; 16 frames",
        "https://github.com/swook/EVE",
    ),
    "EyeNet + GazeRefineNet (EVE Refine)": (
        "recurrent eye model with screen-video input; 16 frames",
        "https://github.com/swook/EVE",
    ),
    "Gaze360 (LSTM Sequence T=7)": (
        "bidirectional LSTM; 7 frames",
        "https://github.com/erkil1452/gaze360",
    ),
    "Differential Gaze — временная модель PRECOG": (
        "temporal gaze model with calibration frames",
        "https://arxiv.org/abs/2610.11036",
    ),
    "ARGaze": (
        "causal egocentric scene-video model; no eye image input",
        "https://arxiv.org/abs/2602.05132",
    ),
    "ST-Gaze (без SCPT)": (
        "eye/face spatio-temporal model; GRU; single camera",
        "https://u0172623.pages.gitlab.kuleuven.be/ST-Gaze/",
    ),
    "FE-NET (Ren et al.)": (
        "face/eye temporal model with GRU",
        "https://doi.org/10.1109/ACCESS.2023.3317013",
    ),
    "STTDN (Static Transformer Temporal Differential Network)": (
        "static and temporal branches for face/eye video",
        "https://www.mdpi.com/2227-7390/11/3/686",
    ),
}

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(URL, timeout=30) as response:
    sheet = list(csv.reader(io.StringIO(response.read().decode("utf-8-sig"))))

if not sheet or len(sheet[0]) < 3:
    raise ValueError("Google Sheet export does not contain expected model/input columns")

header = [cell.strip() for cell in sheet[0]]
if "Название модели / Архитектура" not in header or "input" not in header:
    raise ValueError(f"Google Sheet header missing required columns: {header}")
model_col = header.index("Название модели / Архитектура")
input_col = header.index("input")

video_rows = []
experiment_rows = []
for sheet_row, row in enumerate(sheet[1:], start=2):
    if len(row) <= max(model_col, input_col) or "видео" not in row[input_col].casefold():
        continue
    name = row[model_col].strip()
    if "(Tier " in name:
        experiment_rows.append((sheet_row, name))
        continue
    if name not in MODELS:
        raise ValueError(f"Video model in Google Sheet is absent from registry: {name!r} (row {sheet_row})")
    temporal, source = MODELS[name]
    video_rows.append({
        "model": name,
        "sheet_row": sheet_row,
        "input": row[input_col].strip(),
        "temporal": temporal,
        "source": source,
    })

found = {row["model"] for row in video_rows}
missing = set(MODELS) - found
if missing:
    raise ValueError(f"Models registered as video are absent or no longer video rows in the Sheet: {sorted(missing)}")

path = ROOT / "docs/models/video_model_registry.csv"
with path.open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["model", "sheet_row", "input", "temporal", "source"])
    writer.writeheader()
    writer.writerows(video_rows)

print(f"Verified {len(video_rows)} video-input models from the Google Sheet; wrote {path}")
