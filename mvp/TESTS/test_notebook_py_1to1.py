"""Enforce strict 1:1 presence of all gaze_pipeline .py modules inside sorted .ipynb notebooks."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MVP_DIR = PROJECT_ROOT / "mvp"
NOTEBOOKS_DIR = MVP_DIR / "notebooks"
PIPELINE_DIR = MVP_DIR / "gaze_pipeline"


def test_every_gaze_pipeline_module_exists_1_to_1_in_sorted_notebooks() -> None:
    notebook_paths = sorted(NOTEBOOKS_DIR.rglob("*.ipynb"))
    assert notebook_paths, "Expected notebooks under mvp/notebooks"

    cell_sources: list[tuple[Path, str]] = []
    for nb_path in notebook_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "code":
                cell_sources.append((nb_path, "".join(cell.get("source", [])).strip()))

    missing_modules: list[str] = []
    for py_path in sorted(PIPELINE_DIR.glob("*.py")):
        if py_path.name == "__init__.py":
            continue
        expected = py_path.read_text(encoding="utf-8").strip()
        if not any(src == expected for _, src in cell_sources):
            missing_modules.append(py_path.name)

    assert not missing_modules, (
        f"Modules missing 1:1 representation in mvp/notebooks/**/*.ipynb: {missing_modules}"
    )


def test_notebooks_are_sorted_into_category_folders() -> None:
    loose_in_mvp = [p.name for p in MVP_DIR.glob("*.ipynb")]
    loose_in_notebooks = [p.name for p in NOTEBOOKS_DIR.glob("*.ipynb")]
    assert not loose_in_mvp, f"Unexpected .ipynb in mvp root: {loose_in_mvp}"
    assert not loose_in_notebooks, f"Unexpected unsorted .ipynb in mvp/notebooks root: {loose_in_notebooks}"
    assert (PROJECT_ROOT / "DATA" / "eve" / "eve_data_audit.ipynb").is_file()
    assert (PROJECT_ROOT / "DATA" / "rtgene" / "rtgene_data_analysis.ipynb").is_file()
    assert (PROJECT_ROOT / "docs" / "AGENTS" / "AGENTS.md").is_file()
