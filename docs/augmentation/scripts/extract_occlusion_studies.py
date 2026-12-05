"""Extract the source tables; requires requests and the pdftotext executable."""

import csv
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

assets = Path(__file__).resolve().parents[1] / "assets"
pdf_url = "https://repository.tudelft.nl/file/File_17c85dde-ec6a-4110-805f-b524097d9551"
xml_url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11433013/fullTextXML"

response = requests.get(pdf_url, timeout=90)
response.raise_for_status()
raw = subprocess.run(["pdftotext", "-layout", "-", "-"], input=response.content, capture_output=True, check=True).stdout.decode("utf-8").replace("\r\n", "\n")
baseline = raw[raw.index("Calibration        Model        Angular error"):]
section = raw[raw.index("Circular Shift\n"):]
section = section[:section.index("Cropping\n")]
rows = []
for model in ("AlexNet", "ResNet18"):
    reference = re.search(rf"{model}\s+([\d.]+)±([\d.]+)", baseline)
    result = re.search(rf"{model}\s+-\s+([\d.]+)±([\d.]+)\s+[-\d.]+\s+([\d.]+)", section[section.index("Erasing")-150:])
    if not reference or not result:
        raise ValueError(f"Could not locate {model} results in source")
    rows.append([model, reference[1], reference[2], result[1], result[2], result[3]])
with (assets / "gaze_erasing_ablation.csv").open("w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows([["model", "baseline_deg", "baseline_mean_absolute_deviation_deg", "erasing_deg", "erasing_mean_absolute_deviation_deg", "reported_p_value"], *rows])

response = requests.get(xml_url, timeout=90)
response.raise_for_status()
root = ET.fromstring(response.content)
tables = [t for t in root.iter("table-wrap") if "Pretrain" in " ".join(t.itertext()) and "Augmentation" in " ".join(t.itertext())]
if len(tables) != 1:
    raise ValueError(f"Expected one source table, got {len(tables)}")
rows = [[" ".join("".join(cell.itertext()).split()) for cell in tr if cell.tag in ("td", "th")] for tr in tables[0].iter("tr")]
rows = [row for row in rows if row]
with (assets / "cutout_gaze_study.csv").open("w", encoding="utf-8", newline="") as f:
    csv.writer(f).writerows(rows)
print("Source CSV tables updated")
