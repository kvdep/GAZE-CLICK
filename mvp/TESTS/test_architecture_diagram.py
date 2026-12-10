"""Tests for interactive vector SVG drill-down architecture explorer and diagram cache."""
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaze_pipeline.architecture_diagram import (
    DIAGRAM_MEMORY_CACHE,
    attach_live_subgraphs,
    build_full_module_diagram,
    extract_module_kwargs,
    get_or_render_diagram,
    render_interactive_svg_diagram,
    trace_module_hierarchy,
)


def test_render_interactive_svg_diagram_embeds_valid_nodes_edges_and_controls():
    nodes = [
        {"id": "in", "label": "Input", "sub": "(B, T, 4, 3, 128, 128)", "role": "io", "x": 0, "y": 0},
        {"id": "enc", "label": "Backbone", "sub": "Frozen Conv", "role": "frozen", "x": 260, "y": 0},
        {"id": "adp", "label": "Adapter", "sub": "Trainable", "role": "adapter", "x": 520, "y": 0},
    ]
    edges = [
        ("in", "enc", "RGB"),
        ("enc", "adp", "128d"),
    ]
    html = render_interactive_svg_diagram("Test Graph", nodes, edges, height_px=380)
    assert "<svg" in html
    assert "Test Graph" in html
    assert "height:380px" in html
    assert "_zin" in html and "_zout" in html and "_fit" in html
    assert "_crumbs" in html and "_back" in html and "_inspector" in html
    assert "wheel" in html and "mousedown" in html and "mousemove" in html and "dblclick" in html
    m = re.search(r"const data = (\{.*?\});", html)
    assert m is not None
    parsed = json.loads(m.group(1))
    assert len(parsed["nodes"]) == 3
    assert len(parsed["edges"]) == 2
    assert {n["id"] for n in parsed["nodes"]} == {"in", "enc", "adp"}


def test_live_trace_drilldown_kwargs_and_caching(tmp_path):
    class ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, batch_first=True),
                num_layers=2,
            )

        def forward(self, x):
            y = self.conv(x).mean(dim=(-2, -1)).unsqueeze(1)
            return self.encoder(y)

    mod = ToyBlock()
    x = torch.randn(1, 3, 16, 16)
    trace = trace_module_hierarchy(mod, lambda: mod(x))
    assert trace["conv"]["out_shape"] == "(1, 8, 8, 8)"
    assert trace["conv"]["kwargs"]["kernel_size"] == "(3, 3)"
    assert trace["conv"]["kwargs"]["stride"] == "(2, 2)"
    assert trace["encoder"]["kwargs"]["num_layers"] == "2"

    top_nodes = [
        {"id": "c", "label": "Conv", "sub": "3->8", "role": "trainable", "x": 0, "y": 0, "module_path": "conv"},
        {"id": "e", "label": "Transformer", "sub": "2 layers", "role": "trainable", "x": 260, "y": 0, "module_path": "encoder"},
    ]
    enriched = attach_live_subgraphs(top_nodes, mod, trace, max_depth=4)
    assert enriched[1]["children"] is not None
    # Drill into encoder -> layers -> 0 -> self_attn
    enc_kids = {n["id"]: n for n in enriched[1]["children"]["nodes"]}
    assert "layers" in enc_kids and enc_kids["layers"]["children"] is not None

    calls = {"n": 0}
    def _build():
        calls["n"] += 1
        return build_full_module_diagram("ToyBlock Full", mod, lambda: mod(x), max_depth=4)

    DIAGRAM_MEMORY_CACHE.clear()
    html1 = get_or_render_diagram("unit_test_toy_block", _build, disk_cache_dir=tmp_path)
    html2 = get_or_render_diagram("unit_test_toy_block", _build, disk_cache_dir=tmp_path)
    assert calls["n"] == 1
    uid1 = re.search(r"arch_[0-9a-f]{10}", html1).group(0)
    uid2 = re.search(r"arch_[0-9a-f]{10}", html2).group(0)
    assert uid1 != uid2  # Safe to embed twice in the same notebook!
    assert (tmp_path / f"v2_drilldown_inspector__unit_test_toy_block.html").is_file()
