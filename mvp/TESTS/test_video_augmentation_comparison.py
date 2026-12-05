import ast
import copy
import json
import numbers
import subprocess
import unittest
from pathlib import Path

import albumentations as A
import cv2
import numpy as np


PROJECT_ROOT = Path(r"D:\ПРОФ\ВУЗ\ВКР\mvp")
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "video_augmentation_lab_old_comparison.ipynb"


def load_notebook_and_helpers():
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    helper_cell = "".join(notebook["cells"][2]["source"])
    syntax_tree = ast.parse(helper_cell)
    initial_configs = next(
        ast.literal_eval(node.value)
        for node in syntax_tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "initial_configs" for target in node.targets)
    )
    helper_start = helper_cell.find("\nimport copy\nimport enum\n")
    if helper_start < 0:
        raise AssertionError("Не найден блок функций интерактивного сравнения")

    namespace = {
        "A": A,
        "cv2": cv2,
        "np": np,
        "subprocess": subprocess,
        "OUT": PROJECT_ROOT / "TESTS" / "temporary-output",
        "fps": 30.0,
        "SEED": 42,
        "initial_configs": copy.deepcopy(initial_configs),
        "configs": {item["name"]: copy.deepcopy(item) for item in initial_configs},
        "apply_clip": lambda *args, **kwargs: None,
    }
    exec(helper_cell[helper_start + 1 :], namespace)
    return notebook, initial_configs, namespace


class VideoAugmentationComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook, cls.original_configs, cls.namespace = load_notebook_and_helpers()

    def test_all_notebook_code_cells_parse(self):
        code_cells = [cell for cell in self.notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 87)
        for index, cell in enumerate(self.notebook["cells"]):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"cell-{index}")

    def test_all_84_augmentation_cells_use_the_comparison_gallery(self):
        gallery_cells = [
            cell
            for cell in self.notebook["cells"]
            if cell.get("cell_type") == "code"
            and "show_augmentation_lab(name, clip[:PREVIEW_FRAMES])" in "".join(cell.get("source", []))
        ]
        self.assertEqual(len(gallery_cells), 84)
        self.assertTrue(all(cell.get("execution_count") is not None for cell in gallery_cells))
        for cell in gallery_cells:
            html_outputs = [
                "".join(output["data"]["text/html"])
                if isinstance(output["data"]["text/html"], list)
                else output["data"]["text/html"]
                for output in cell.get("outputs", [])
                if "text/html" in output.get("data", {})
            ]
            self.assertTrue(
                any("data:video/mp4;base64," in value for value in html_outputs),
                "".join(cell.get("source", [])).splitlines()[0],
            )
        widget_state = (
            self.notebook.get("metadata", {})
            .get("widgets", {})
            .get("application/vnd.jupyter.widget-state+json", {})
            .get("state", {})
        )
        self.assertGreater(len(widget_state), 0)
        self.assertEqual(len(self.namespace["TUNABLE_PARAMS"]), 84)

    def test_additive_noise_enumerates_every_documented_category_pair(self):
        params = next(item["params"] for item in self.original_configs if item["name"] == "AdditiveNoise")
        specs = self.namespace["_build_category_specs"](
            "AdditiveNoise",
            params,
            set(self.namespace["TUNABLE_PARAMS"]["AdditiveNoise"]),
        )
        combinations = self.namespace["_make_combinations"](specs)
        self.assertEqual(len(combinations), 12)
        self.assertEqual(combinations[0], ("uniform", "constant"))
        self.assertEqual(combinations[-1], ("beta", "shared"))

    def test_unlisted_advanced_blur_parameter_keeps_its_original_range(self):
        params = next(
            item["params"]
            for item in self.namespace["initial_configs"]
            if item["name"] == "AdvancedBlur"
        )
        self.assertEqual(params["beta_limit"], (0.5, 8.0))

    def test_numeric_widgets_can_be_built_for_all_augmentations(self):
        for item in self.original_configs:
            controls, sliders = self.namespace["_build_numeric_controls"](
                item["name"],
                item["params"],
                set(self.namespace["TUNABLE_PARAMS"].get(item["name"], [])),
            )
            self.assertEqual(len(sliders), sum(len(control["parts"]) for control in controls), item["name"])

    def test_all_documented_category_combinations_construct_valid_transforms(self):
        for item in self.namespace["initial_configs"]:
            name = item["name"]
            specs = self.namespace["_build_category_specs"](
                name,
                item["params"],
                set(self.namespace["TUNABLE_PARAMS"].get(name, [])),
            )
            combinations = self.namespace["_make_combinations"](specs)
            for combination in combinations:
                params = self.namespace["_apply_category_values"](item["params"], specs, combination)
                getattr(A, name)(**params, p=1.0)

    def test_slider_sets_both_random_range_bounds_to_selected_value(self):
        params = {"blur_limit": (3, 7)}
        controls, sliders = self.namespace["_build_numeric_controls"]("Blur", params, {"blur_limit"})
        widget_key = "Blur__blur_limit"
        self.assertIn(widget_key, sliders)
        self.assertEqual(sliders[widget_key].min, 3)
        self.assertEqual(sliders[widget_key].max, 7)
        values = {key: widget.value for key, widget in sliders.items()}
        values[widget_key] = 6
        updated = self.namespace["_apply_slider_values"]("Blur", params, controls, values)
        self.assertEqual(updated["blur_limit"], (6, 6))

    def test_all_numeric_two_value_ranges_are_collapsed_after_setup(self):
        helper_configs = self.namespace["initial_configs"]
        for item in helper_configs:
            fields = self.namespace["_schema_fields"](item["name"])
            tunable_keys = self.namespace["TUNABLE_PARAMS"].get(item["name"], [])
            for key, value in item["params"].items():
                if key not in tunable_keys:
                    continue
                if not (
                    isinstance(value, (tuple, list))
                    and len(value) == 2
                    and all(isinstance(part, numbers.Real) and not isinstance(part, bool) for part in value)
                ):
                    continue
                annotation = getattr(fields.get(key), "annotation", None)
                if self.namespace["_is_category_only"](annotation):
                    continue
                if self.namespace["_annotation_has_number"](annotation):
                    self.assertEqual(value[0], value[1], f"{item['name']}.{key}")


if __name__ == "__main__":
    unittest.main()
