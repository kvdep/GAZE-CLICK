"""Enforce clean interactive notebooks: forbid raw 'Модуль 1:1' file dumps and keep folders sorted."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MVP_DIR = PROJECT_ROOT / "mvp"
NOTEBOOKS_DIR = MVP_DIR / "notebooks"


def test_no_raw_module_1to1_paste_dumps_in_notebooks() -> None:
    notebook_paths = sorted(NOTEBOOKS_DIR.rglob("*.ipynb"))
    assert notebook_paths, "Expected notebooks under mvp/notebooks"

    offenders: list[str] = []
    banned_markers = ("Модуль `1:1`", "Исходный код `1:1`", "Исходный код 1:1")
    for nb_path in notebook_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            src = "".join(cell.get("source", []))
            if any(marker in src for marker in banned_markers):
                offenders.append(f"{nb_path.relative_to(NOTEBOOKS_DIR)}[cell {idx}]")

    assert not offenders, (
        f"Raw 'Модуль 1:1' script dumps are prohibited in notebooks; remove them: {offenders}"
    )


def test_notebooks_are_sorted_into_category_folders() -> None:
    loose_in_mvp = [p.name for p in MVP_DIR.glob("*.ipynb")]
    loose_in_notebooks = [p.name for p in NOTEBOOKS_DIR.glob("*.ipynb")]
    assert not loose_in_mvp, f"Unexpected .ipynb in mvp root: {loose_in_mvp}"
    assert not loose_in_notebooks, f"Unexpected unsorted .ipynb in mvp/notebooks root: {loose_in_notebooks}"
    assert (PROJECT_ROOT / "DATA" / "eve" / "eve_data_audit.ipynb").is_file()
    assert (PROJECT_ROOT / "DATA" / "rtgene" / "rtgene_data_analysis.ipynb").is_file()
    assert (PROJECT_ROOT / "docs" / "AGENTS" / "AGENTS.md").is_file()

