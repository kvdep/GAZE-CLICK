"""Tests for interactive vector SVG architecture diagram renderer."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaze_pipeline.architecture_diagram import render_interactive_svg_diagram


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
    # Interactive controls: zoom in/out/fit, drag, resize
    assert "_zin" in html and "_zout" in html and "_fit" in html
    assert "wheel" in html and "mousedown" in html and "mousemove" in html
    # Embedded JSON payload must parse cleanly and preserve all nodes/edges
    m = re.search(r"const data = (\{.*?\});", html)
    assert m is not None
    parsed = json.loads(m.group(1))
    assert len(parsed["nodes"]) == 3
    assert len(parsed["edges"]) == 2
    assert {n["id"] for n in parsed["nodes"]} == {"in", "enc", "adp"}
