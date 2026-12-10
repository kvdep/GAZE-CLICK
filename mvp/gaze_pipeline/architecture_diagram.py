"""Self-contained interactive vector SVG architecture explorer with click-to-drill-down,
live PyTorch forward-hook shape/kwarg inspection, and in-memory + disk caching.

Zero external CDN dependencies: works natively in Jupyter and VS Code notebooks.
Supports mouse-wheel zoom, canvas pan, draggable blocks with live arrow rerouting,
corner resize grips, single-click kwarg/shape inspector, and recursive module drill-down.
"""
from __future__ import annotations

import html as html_lib
import inspect
import json
import re
import uuid
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn


DIAGRAM_SCHEMA_VERSION = "v2_drilldown_inspector"
DEFAULT_DIAGRAM_CACHE_DIR = Path(__file__).resolve().parents[1] / "experiments" / "diagram_cache"
DIAGRAM_MEMORY_CACHE: dict[str, str] = {}

ROLE_STYLES = {
    "io": {"fill": "#1e3a5f", "stroke": "#60a5fa", "badge": "#3b82f6", "tag": "IO"},
    "frozen": {"fill": "#27303f", "stroke": "#94a3b8", "badge": "#64748b", "tag": "FROZEN"},
    "trainable": {"fill": "#143d2e", "stroke": "#34d399", "badge": "#10b981", "tag": "TRAINABLE"},
    "adapter": {"fill": "#4a300d", "stroke": "#fbbf24", "badge": "#f59e0b", "tag": "ADAPTER"},
    "op": {"fill": "#2f2247", "stroke": "#c084fc", "badge": "#a855f7", "tag": "OP"},
}

_KWARG_ATTR_NAMES = (
    "in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups",
    "in_features", "out_features", "input_size", "hidden_size", "num_layers", "bidirectional",
    "batch_first", "dropout", "p", "d_model", "nhead", "num_heads", "dim_feedforward",
    "embed_dim", "normalized_shape", "num_features", "num_groups", "eps", "momentum",
    "output_size", "rank", "alpha", "scale", "feature_dim", "adapter_dim", "fusion_type",
    "num_views", "bottleneck_channels", "temporal_kernel", "negative_slope", "inplace",
    "channels", "maps", "seq_len", "max_frames", "affine", "elementwise_affine",
)

_RESIDUAL_CLASS_HINTS = (
    "BasicBlock", "Bottleneck", "MBConv", "CNBlock", "ConvResidualAdapter2D",
    "CrossViewFusionAdapter", "VideoTemporalAdapter", "LowRankAdapter",
    "TransformerEncoderLayer", "TransformerDecoderLayer", "SelfAttentionModule",
    "SCPTGazeTransform", "C3k2", "C2PSA",
)


def _format_tensor_shapes(obj: Any) -> str:
    """Format tensor / nested sequence / dict output into a compact readable shape string."""
    if isinstance(obj, torch.Tensor):
        return "(" + ", ".join(str(int(d)) for d in obj.shape) + ")"
    if isinstance(obj, (tuple, list)):
        parts = [_format_tensor_shapes(x) for x in obj if x is not None]
        parts = [p for p in parts if p]
        if not parts:
            return ""
        return parts[0] if len(parts) == 1 else " , ".join(parts[:3])
    if isinstance(obj, dict):
        parts = []
        for k, v in list(obj.items())[:3]:
            s = _format_tensor_shapes(v)
            if s:
                parts.append(f"{k}:{s}")
        return "{" + ", ".join(parts) + "}" if parts else ""
    return ""


def _safe_scalar_repr(val: Any) -> str | None:
    if isinstance(val, (bool, int, float, str)):
        return repr(val) if isinstance(val, str) else str(val)
    if isinstance(val, (tuple, list)) and len(val) <= 6 and all(isinstance(x, (bool, int, float, str)) for x in val):
        return str(tuple(val)) if isinstance(val, tuple) else str(list(val))
    return None


def extract_module_kwargs(mod: nn.Module) -> dict[str, str]:
    """Introspect live constructor kwargs and PyTorch layer attributes without hardcoding."""
    out: dict[str, str] = {}
    for attr in _KWARG_ATTR_NAMES:
        if hasattr(mod, attr):
            val = getattr(mod, attr)
            if attr == "bias":
                out["bias"] = str(val is not None)
                continue
            s = _safe_scalar_repr(val)
            if s is not None:
                out[attr] = s
    if hasattr(mod, "bias") and "bias" not in out:
        b = getattr(mod, "bias")
        if isinstance(b, (torch.Tensor, bool)) or b is None:
            out["bias"] = str(b is not None and b is not False)
    try:
        sig = inspect.signature(type(mod).__init__)
        for pname, param in sig.parameters.items():
            if pname in ("self", "args", "kwargs") or pname in out:
                continue
            if hasattr(mod, pname):
                s = _safe_scalar_repr(getattr(mod, pname))
                if s is not None:
                    out[pname] = s
    except (TypeError, ValueError):
        pass
    return out


def _infer_module_role(mod: nn.Module, total_params: int, trainable_params: int) -> str:
    cname = type(mod).__name__
    if any(k in cname for k in ("Adapter", "LowRank", "SCPT", "CrossView", "SpatialGrid")):
        return "adapter"
    if total_params == 0:
        return "op"
    if trainable_params == 0:
        return "frozen"
    return "trainable"


def trace_module_hierarchy(
    root: nn.Module,
    forward_fn: Callable[[], Any],
) -> dict[str, dict[str, Any]]:
    """Run one real forward pass with hooks on all submodules and collect shapes, params, and kwargs."""
    records: dict[str, dict[str, Any]] = {}
    handles = []

    for mod_path, mod in root.named_modules():
        tot = sum(p.numel() for p in mod.parameters())
        trn = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        records[mod_path] = {
            "module_path": mod_path or "<root>",
            "class_name": type(mod).__name__,
            "in_shape": "",
            "out_shape": "",
            "calls": 0,
            "params_total": int(tot),
            "params_trainable": int(trn),
            "role": _infer_module_role(mod, tot, trn),
            "kwargs": extract_module_kwargs(mod),
            "extra_repr": (mod.extra_repr() or "")[:240],
        }

        def _make_hook(key: str):
            def _hook(_m, inputs, output):
                rec = records[key]
                rec["calls"] += 1
                if rec["calls"] == 1:
                    rec["in_shape"] = _format_tensor_shapes(inputs)
                    rec["out_shape"] = _format_tensor_shapes(output)
            return _hook

        handles.append(mod.register_forward_hook(_make_hook(mod_path)))

    was_training = root.training
    root.eval()
    try:
        with torch.inference_mode():
            forward_fn()
    finally:
        for h in handles:
            h.remove()
        if was_training:
            root.train()
    return records


def _compact_param_count(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _layout_linear_chain(
    nodes: list[dict[str, Any]],
    *,
    cols: int = 4,
    x_step: float = 248.0,
    y_step: float = 124.0,
    w: float = 212.0,
    h: float = 82.0,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """Arrange a sequence of child modules into a readable serpentine grid with routing edges."""
    edges: list[tuple[str, str, str]] = []
    for idx, node in enumerate(nodes):
        row = idx // cols
        col = idx % cols
        # Serpentine odd rows right-to-left so arrows between rows stay short and clean.
        visual_col = col if (row % 2 == 0) else (cols - 1 - col)
        node["x"] = 20.0 + visual_col * x_step
        node["y"] = 20.0 + row * y_step
        node.setdefault("w", w)
        node.setdefault("h", h)
        if idx > 0:
            prev_out = nodes[idx - 1].get("details", {}).get("out_shape", "")
            short_lbl = prev_out if len(prev_out) <= 26 else ""
            edges.append((nodes[idx - 1]["id"], node["id"], short_lbl))
    return nodes, edges


def build_drilldown_subgraph(
    mod: nn.Module,
    prefix: str,
    trace_map: dict[str, dict[str, Any]],
    *,
    max_depth: int = 4,
    _depth: int = 0,
) -> dict[str, Any] | None:
    """Recursively build an interactive child graph for any composite nn.Module."""
    if _depth >= max_depth:
        return None
    children = list(mod.named_children())
    if not children:
        return None

    child_nodes: list[dict[str, Any]] = []
    for cname, child in children:
        cpath = f"{prefix}.{cname}" if prefix else cname
        rec = trace_map.get(cpath, {
            "module_path": cpath,
            "class_name": type(child).__name__,
            "in_shape": "",
            "out_shape": "",
            "calls": 0,
            "params_total": sum(p.numel() for p in child.parameters()),
            "params_trainable": sum(p.numel() for p in child.parameters() if p.requires_grad),
            "role": _infer_module_role(
                child,
                sum(p.numel() for p in child.parameters()),
                sum(p.numel() for p in child.parameters() if p.requires_grad),
            ),
            "kwargs": extract_module_kwargs(child),
            "extra_repr": (child.extra_repr() or "")[:240],
        })
        sub_parts = []
        if rec.get("out_shape"):
            shape_str = rec["out_shape"]
            if rec.get("calls", 0) > 1:
                shape_str += f" ×{rec['calls']}"
            sub_parts.append(shape_str)
        elif rec.get("kwargs"):
            kv_preview = ", ".join(f"{k}={v}" for k, v in list(rec["kwargs"].items())[:2])
            sub_parts.append(kv_preview)
        if rec.get("params_total", 0) > 0:
            sub_parts.append(f"{_compact_param_count(rec['params_total'])} params")
        sub_graph = build_drilldown_subgraph(
            child, cpath, trace_map, max_depth=max_depth, _depth=_depth + 1
        )
        child_nodes.append({
            "id": cname,
            "label": f"{cname}: {rec['class_name']}",
            "sub": " | ".join(sub_parts) if sub_parts else rec["class_name"],
            "role": rec["role"],
            "details": rec,
            "children": sub_graph,
        })

    # Add explicit IO anchor nodes inside the subgraph so entry/exit dimensions are crystal clear.
    parent_rec = trace_map.get(prefix, {})
    in_node = {
        "id": "__in__",
        "label": "Вход модуля",
        "sub": parent_rec.get("in_shape") or "input tensor",
        "role": "io",
        "details": {
            "module_path": f"{prefix or '<root>'}.__input__",
            "class_name": "ModuleInput",
            "in_shape": parent_rec.get("in_shape", ""),
            "out_shape": parent_rec.get("in_shape", ""),
            "calls": parent_rec.get("calls", 0),
            "params_total": 0,
            "params_trainable": 0,
            "kwargs": {},
            "extra_repr": "",
        },
        "children": None,
    }
    out_node = {
        "id": "__out__",
        "label": "Выход модуля",
        "sub": parent_rec.get("out_shape") or "output tensor",
        "role": "io",
        "details": {
            "module_path": f"{prefix or '<root>'}.__output__",
            "class_name": "ModuleOutput",
            "in_shape": parent_rec.get("out_shape", ""),
            "out_shape": parent_rec.get("out_shape", ""),
            "calls": parent_rec.get("calls", 0),
            "params_total": 0,
            "params_trainable": 0,
            "kwargs": {},
            "extra_repr": "",
        },
        "children": None,
    }
    all_nodes = [in_node, *child_nodes, out_node]
    cols = 4 if len(all_nodes) <= 12 else 5
    laid_nodes, edges = _layout_linear_chain(all_nodes, cols=cols)

    # Mark skip/residual connection visually for known residual blocks.
    if any(hint in type(mod).__name__ for hint in _RESIDUAL_CLASS_HINTS):
        edges.append(("__in__", "__out__", "residual skip (+)"))

    return {"nodes": laid_nodes, "edges": edges}


def attach_live_subgraphs(
    nodes: list[dict[str, Any]],
    root_module: nn.Module,
    trace_map: dict[str, dict[str, Any]],
    *,
    max_depth: int = 4,
) -> list[dict[str, Any]]:
    """Bind top-level conceptual diagram nodes (via optional `module_path`) to live PyTorch subgraphs & kwargs."""
    mod_lookup = dict(root_module.named_modules())
    enriched: list[dict[str, Any]] = []
    for node in nodes:
        copy_node = dict(node)
        mpath = copy_node.pop("module_path", None)
        if mpath is not None and mpath in mod_lookup:
            submod = mod_lookup[mpath]
            rec = dict(trace_map.get(mpath, {}))
            if "details" in copy_node and isinstance(copy_node["details"], dict):
                rec.update(copy_node["details"])
            copy_node["details"] = rec
            if copy_node.get("children") is None:
                copy_node["children"] = build_drilldown_subgraph(
                    submod, mpath, trace_map, max_depth=max_depth
                )
        enriched.append(copy_node)
    return enriched


def _normalize_graph_dict(nodes: list[dict[str, Any]], edges: list[tuple[str, str, str]]) -> dict[str, Any]:
    norm_nodes = []
    for n in nodes:
        role = n.get("role", "op")
        st = ROLE_STYLES.get(role, ROLE_STYLES["op"])
        raw_children = n.get("children")
        norm_children = (
            _normalize_graph_dict(raw_children["nodes"], raw_children["edges"])
            if isinstance(raw_children, dict) and raw_children.get("nodes")
            else None
        )
        norm_nodes.append({
            "id": str(n["id"]),
            "label": str(n["label"]),
            "sub": str(n.get("sub", "")),
            "role": role,
            "tag": str(n.get("tag", st["tag"])),
            "fill": st["fill"],
            "stroke": st["stroke"],
            "badge": st["badge"],
            "x": float(n.get("x", 20.0)),
            "y": float(n.get("y", 20.0)),
            "w": float(n.get("w", 206.0)),
            "h": float(n.get("h", 76.0)),
            "details": n.get("details") or None,
            "children": norm_children,
        })
    norm_edges = [
        {"src": str(e[0]), "dst": str(e[1]), "label": str(e[2]) if len(e) > 2 else ""}
        if not isinstance(e, dict)
        else {"src": str(e["src"]), "dst": str(e["dst"]), "label": str(e.get("label", ""))}
        for e in edges
    ]
    return {"nodes": norm_nodes, "edges": norm_edges}


def render_interactive_svg_diagram(
    title: str,
    nodes: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    *,
    height_px: int = 460,
) -> str:
    """Return standalone HTML+SVG+JS for an interactive pan/zoom/drag/resize/drill-down graph."""
    uid = f"arch_{uuid.uuid4().hex[:10]}"
    root_graph = _normalize_graph_dict(nodes, edges)
    payload = json.dumps(root_graph, ensure_ascii=False).replace("</script>", "<\\/script>")
    safe_title = html_lib.escape(str(title))

    return f"""
<div id="{uid}_wrap" data-arch-svg="v2" style="border:1px solid #334155;border-radius:10px;background:#0f172a;color:#f8fafc;font-family:Segoe UI,Inter,Arial,sans-serif;margin:10px 0 16px 0;overflow:hidden;">
  <div style="display:flex;align-items:center;justify-content:space-between;padding:8px 12px;background:#1e293b;border-bottom:1px solid #334155;flex-wrap:wrap;gap:8px;">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      <button id="{uid}_back" style="display:none;background:#0284c7;color:#fff;border:none;border-radius:5px;padding:3px 9px;font-size:12px;font-weight:600;cursor:pointer;">← Назад</button>
      <div id="{uid}_crumbs" style="font-weight:700;font-size:13.5px;color:#f8fafc;display:flex;align-items:center;gap:5px;flex-wrap:wrap;">{safe_title}</div>
    </div>
    <div style="display:flex;align-items:center;gap:10px;font-size:11px;flex-wrap:wrap;">
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#3b82f6;display:inline-block;"></span>IO</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#64748b;display:inline-block;"></span>FROZEN</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#10b981;display:inline-block;"></span>TRAINABLE</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#f59e0b;display:inline-block;"></span>ADAPTER</span>
      <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;border-radius:2px;background:#a855f7;display:inline-block;"></span>OP</span>
      <button id="{uid}_zin"  style="background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:2px 8px;cursor:pointer;">+</button>
      <button id="{uid}_zout" style="background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:2px 8px;cursor:pointer;">−</button>
      <button id="{uid}_fit"  style="background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:4px;padding:2px 8px;cursor:pointer;">Fit</button>
    </div>
  </div>
  <div style="position:relative;width:100%;height:{int(height_px)}px;user-select:none;">
    <svg id="{uid}_svg" width="100%" height="100%" style="display:block;cursor:grab;background:radial-gradient(#1e293b 1px, transparent 1px);background-size:18px 18px;">
      <defs>
        <marker id="{uid}_arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>
        </marker>
        <marker id="{uid}_arrow_skip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
        </marker>
      </defs>
      <g id="{uid}_viewport">
        <g id="{uid}_edges"></g>
        <g id="{uid}_nodes"></g>
      </g>
    </svg>
    <div style="position:absolute;bottom:6px;right:10px;font-size:11px;color:#94a3b8;background:rgba(15,23,42,0.86);padding:3px 8px;border-radius:4px;pointer-events:none;">
      Клик: инспектор/kwargs | Двойной клик по ⊕: погрузиться | Колесо: масштаб | Фон: сдвиг | Блок: тащить | ◢: размер
    </div>
  </div>
  <div id="{uid}_inspector" style="display:none;padding:10px 14px;background:#111c33;border-top:1px solid #334155;font-size:12px;line-height:1.45;"></div>
</div>
<script>
(function() {{
  const data = {payload};
  const rootTitle = {json.dumps(str(title), ensure_ascii=False)};
  const svg = document.getElementById("{uid}_svg");
  const vp = document.getElementById("{uid}_viewport");
  const edgeLayer = document.getElementById("{uid}_edges");
  const nodeLayer = document.getElementById("{uid}_nodes");
  const crumbsEl = document.getElementById("{uid}_crumbs");
  const backBtn = document.getElementById("{uid}_back");
  const inspectorEl = document.getElementById("{uid}_inspector");
  if (!svg || !vp) return;

  const NS = "http://www.w3.org/2000/svg";
  const navStack = [{{ title: rootTitle, graph: data }}];
  let currentGraph = data;
  let nodeMap = new Map();
  let selectedId = null;
  let tx = 20, ty = 20, scale = 1.0;

  function esc(s) {{
    return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  }}

  function applyTransform() {{
    vp.setAttribute("transform", `translate(${{tx}},${{ty}}) scale(${{scale}})`);
  }}

  function fitView() {{
    if (!currentGraph.nodes.length) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of currentGraph.nodes) {{
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + n.w);
      maxY = Math.max(maxY, n.y + n.h);
    }}
    const rect = svg.getBoundingClientRect();
    const cw = Math.max(rect.width || 920, 320);
    const ch = Math.max(rect.height || {int(height_px)}, 220);
    const pad = 30;
    const gw = Math.max(maxX - minX, 1);
    const gh = Math.max(maxY - minY, 1);
    scale = Math.min((cw - pad * 2) / gw, (ch - pad * 2) / gh, 1.2);
    tx = (cw - gw * scale) / 2 - minX * scale;
    ty = (ch - gh * scale) / 2 - minY * scale;
    applyTransform();
  }}

  function el(tag, attrs = {{}}) {{
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  }}

  function edgePath(a, b, isSkip) {{
    const ax = a.x + a.w / 2, ay = a.y + a.h / 2;
    const bx = b.x + b.w / 2, by = b.y + b.h / 2;
    if (isSkip) {{
      const x1 = ax, y1 = a.y;
      const x2 = bx, y2 = b.y;
      const arcY = Math.min(y1, y2) - 44;
      return {{ d: `M ${{x1}} ${{y1}} C ${{x1}} ${{arcY}}, ${{x2}} ${{arcY}}, ${{x2}} ${{y2}}`, mx: (x1 + x2) / 2, my: arcY - 4 }};
    }}
    const dx = bx - ax, dy = by - ay;
    let x1, y1, x2, y2, cx1, cy1, cx2, cy2;
    if (Math.abs(dx) >= Math.abs(dy)) {{
      x1 = dx >= 0 ? a.x + a.w : a.x;
      y1 = ay;
      x2 = dx >= 0 ? b.x : b.x + b.w;
      y2 = by;
      const mid = Math.max(Math.abs(x2 - x1) * 0.45, 28);
      cx1 = x1 + (dx >= 0 ? mid : -mid); cy1 = y1;
      cx2 = x2 - (dx >= 0 ? mid : -mid); cy2 = y2;
    }} else {{
      x1 = ax;
      y1 = dy >= 0 ? a.y + a.h : a.y;
      x2 = bx;
      y2 = dy >= 0 ? b.y : b.y + b.h;
      const mid = Math.max(Math.abs(y2 - y1) * 0.45, 24);
      cx1 = x1; cy1 = y1 + (dy >= 0 ? mid : -mid);
      cx2 = x2; cy2 = y2 - (dy >= 0 ? mid : -mid);
    }}
    return {{ d: `M ${{x1}} ${{y1}} C ${{cx1}} ${{cy1}}, ${{cx2}} ${{cy2}}, ${{x2}} ${{y2}}`, mx: (x1 + x2) / 2, my: (y1 + y2) / 2 - 5 }};
  }}

  function renderEdges() {{
    edgeLayer.innerHTML = "";
    for (const ed of currentGraph.edges) {{
      const a = nodeMap.get(ed.src), b = nodeMap.get(ed.dst);
      if (!a || !b) continue;
      const isSkip = (ed.label || "").toLowerCase().includes("skip") || (ed.label || "").toLowerCase().includes("residual");
      const p = edgePath(a, b, isSkip);
      const pathAttrs = {{
        d: p.d, fill: "none",
        stroke: isSkip ? "#38bdf8" : "#94a3b8",
        "stroke-width": isSkip ? "2" : "2",
        "marker-end": isSkip ? "url(#{uid}_arrow_skip)" : "url(#{uid}_arrow)",
      }};
      if (isSkip) pathAttrs["stroke-dasharray"] = "6,4";
      edgeLayer.appendChild(el("path", pathAttrs));
      if (ed.label) {{
        const t = el("text", {{
          x: p.mx, y: p.my, "text-anchor": "middle", "font-size": "10.5",
          fill: isSkip ? "#7dd3fc" : "#e2e8f0",
          stroke: "#0f172a", "stroke-width": "3", "paint-order": "stroke",
        }});
        t.textContent = ed.label;
        edgeLayer.appendChild(t);
      }}
    }}
  }}

  function renderInspector(node) {{
    if (!node) {{
      inspectorEl.style.display = "none";
      return;
    }}
    const d = node.details || {{}};
    const hasKids = node.children && node.children.nodes && node.children.nodes.length > 0;
    const realKidCount = hasKids ? node.children.nodes.filter(x => x.id !== "__in__" && x.id !== "__out__").length : 0;
    const kwEntries = Object.entries(d.kwargs || {{}});
    const kwHtml = kwEntries.length
      ? `<div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;">` +
        kwEntries.map(([k, v]) => `<span style="background:#1e293b;border:1px solid #475569;border-radius:4px;padding:2px 7px;font-family:Consolas,monospace;font-size:11px;"><span style="color:#93c5fd;">${{esc(k)}}</span>=<span style="color:#fde68a;">${{esc(v)}}</span></span>`).join("") +
        `</div>`
      : `<div style="margin-top:4px;color:#94a3b8;font-size:11px;">kwargs: нет дополнительных гиперпараметров</div>`;

    const extraHtml = d.extra_repr
      ? `<div style="margin-top:5px;color:#cbd5e1;font-family:Consolas,monospace;font-size:11px;background:#0f172a;padding:4px 8px;border-radius:4px;border:1px solid #334155;">${{esc(d.extra_repr)}}</div>`
      : "";

    const shapeInfo = (d.in_shape || d.out_shape)
      ? `<span style="color:#a7f3d0;font-family:Consolas,monospace;">${{esc(d.in_shape || "?")}} → ${{esc(d.out_shape || "?")}}</span>` +
        (d.calls > 1 ? ` <span style="color:#fbbf24;">(вызовов за forward: ×${{d.calls}})</span>` : "")
      : `<span style="color:#cbd5e1;">${{esc(node.sub)}}</span>`;

    const paramInfo = d.params_total !== undefined
      ? ` | Параметры: <b>${{Number(d.params_total).toLocaleString("ru-RU")}}</b> (обучаемых: <b style="color:${{d.params_trainable > 0 ? '#34d399' : '#94a3b8'}};">${{Number(d.params_trainable || 0).toLocaleString("ru-RU")}}</b>)`
      : "";

    const drillBtnHtml = hasKids
      ? `<button id="{uid}_drill_btn" style="background:#f59e0b;color:#0f172a;border:none;border-radius:6px;padding:5px 12px;font-weight:700;font-size:12px;cursor:pointer;white-space:nowrap;">⊕ Погрузиться внутрь (${{realKidCount}} слоёв) →</button>`
      : "";

    inspectorEl.innerHTML = `
      <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <div>
          <div style="font-size:13px;font-weight:700;color:#f8fafc;">
            ${{esc(node.label)}}
            ${{d.class_name ? `<span style="font-weight:400;color:#94a3b8;font-family:Consolas,monospace;margin-left:6px;">[${{esc(d.class_name)}}]</span>` : ""}}
            ${{d.module_path ? `<span style="font-weight:400;color:#60a5fa;font-family:Consolas,monospace;font-size:11px;margin-left:8px;">${{esc(d.module_path)}}</span>` : ""}}
          </div>
          <div style="margin-top:4px;">Тензоры: ${{shapeInfo}}${{paramInfo}}</div>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          ${{drillBtnHtml}}
          <button id="{uid}_close_insp" style="background:#334155;color:#cbd5e1;border:1px solid #475569;border-radius:4px;padding:3px 8px;cursor:pointer;">✕</button>
        </div>
      </div>
      ${{kwHtml}}
      ${{extraHtml}}
    `;
    inspectorEl.style.display = "block";
    const closeBtn = document.getElementById("{uid}_close_insp");
    if (closeBtn) closeBtn.onclick = () => {{ selectedId = null; inspectorEl.style.display = "none"; renderNodes(); }};
    const drillBtn = document.getElementById("{uid}_drill_btn");
    if (drillBtn && hasKids) drillBtn.onclick = () => diveInto(node);
  }}

  function renderCrumbs() {{
    backBtn.style.display = navStack.length > 1 ? "inline-block" : "none";
    crumbsEl.innerHTML = "";
    navStack.forEach((item, idx) => {{
      if (idx > 0) {{
        const sep = document.createElement("span");
        sep.textContent = "▸";
        sep.style.color = "#64748b";
        crumbsEl.appendChild(sep);
      }}
      const span = document.createElement("span");
      span.textContent = item.title;
      if (idx < navStack.length - 1) {{
        span.style.cssText = "color:#38bdf8;cursor:pointer;text-decoration:underline;";
        span.onclick = () => {{
          navStack.length = idx + 1;
          loadLevel(navStack[navStack.length - 1].graph);
        }};
      }} else {{
        span.style.color = "#f8fafc";
      }}
      crumbsEl.appendChild(span);
    }});
  }}

  function diveInto(node) {{
    if (!node || !node.children || !node.children.nodes || !node.children.nodes.length) return;
    navStack.push({{ title: node.label, graph: node.children }});
    loadLevel(node.children);
  }}

  function loadLevel(graph) {{
    currentGraph = graph;
    nodeMap = new Map(currentGraph.nodes.map(n => [n.id, n]));
    selectedId = null;
    inspectorEl.style.display = "none";
    renderCrumbs();
    renderNodes();
    renderEdges();
    setTimeout(fitView, 15);
  }}

  function renderNodes() {{
    nodeLayer.innerHTML = "";
    for (const n of currentGraph.nodes) {{
      const isSelected = n.id === selectedId;
      const hasKids = n.children && n.children.nodes && n.children.nodes.length > 0;
      const realKids = hasKids ? n.children.nodes.filter(x => x.id !== "__in__" && x.id !== "__out__").length : 0;

      const g = el("g", {{ transform: `translate(${{n.x}},${{n.y}})`, style: "cursor:pointer;" }});
      const rect = el("rect", {{
        x: 0, y: 0, width: n.w, height: n.h, rx: 8, ry: 8,
        fill: n.fill,
        stroke: isSelected ? "#facc15" : n.stroke,
        "stroke-width": isSelected ? "3.2" : "2",
      }});
      const badge = el("rect", {{
        x: 8, y: 7, width: Math.max(42, n.tag.length * 6.5 + 10), height: 15, rx: 4,
        fill: n.badge,
      }});
      const badgeText = el("text", {{
        x: 13, y: 17.5, "font-size": "9.5", "font-weight": "700", fill: "#0f172a",
      }});
      badgeText.textContent = n.tag;

      g.appendChild(rect); g.appendChild(badge); g.appendChild(badgeText);

      if (hasKids) {{
        const drillText = `⊕ ${{realKids}}`;
        const dw = Math.max(38, drillText.length * 6.5 + 10);
        const drillPill = el("rect", {{
          x: n.w - dw - 8, y: 6, width: dw, height: 16, rx: 8,
          fill: "#0284c7", stroke: "#38bdf8", "stroke-width": "1",
        }});
        const drillLbl = el("text", {{
          x: n.w - dw / 2 - 8, y: 17, "text-anchor": "middle", "font-size": "9.5", "font-weight": "700", fill: "#f8fafc",
        }});
        drillLbl.textContent = drillText;
        g.appendChild(drillPill); g.appendChild(drillLbl);
      }}

      const fo = el("foreignObject", {{ x: 8, y: 25, width: Math.max(n.w - 18, 40), height: Math.max(n.h - 29, 24) }});
      const div = document.createElement("div");
      div.style.cssText = "color:#f8fafc;font-size:11.8px;line-height:1.25;word-wrap:break-word;overflow:hidden;pointer-events:none;";
      div.innerHTML = `<div style="font-weight:700;">${{esc(n.label)}}</div><div style="font-size:10.3px;color:#cbd5e1;margin-top:2px;">${{esc(n.sub)}}</div>`;
      fo.appendChild(div);

      const grip = el("path", {{
        d: `M ${{n.w - 14}} ${{n.h - 2}} L ${{n.w - 2}} ${{n.h - 14}} L ${{n.w - 2}} ${{n.h - 2}} Z`,
        fill: n.stroke, style: "cursor:nwse-resize;opacity:0.85;",
      }});

      g.appendChild(fo); g.appendChild(grip);
      nodeLayer.appendChild(g);

      g.addEventListener("mousedown", (e) => {{
        if (e.target === grip) return;
        e.stopPropagation();
        const startX = e.clientX, startY = e.clientY;
        const origX = n.x, origY = n.y;
        let moved = false;
        function onMove(ev) {{
          if (Math.hypot(ev.clientX - startX, ev.clientY - startY) > 3) moved = true;
          n.x = origX + (ev.clientX - startX) / scale;
          n.y = origY + (ev.clientY - startY) / scale;
          g.setAttribute("transform", `translate(${{n.x}},${{n.y}})`);
          renderEdges();
        }}
        function onUp() {{
          window.removeEventListener("mousemove", onMove);
          window.removeEventListener("mouseup", onUp);
          if (!moved) {{
            selectedId = n.id;
            renderNodes();
            renderInspector(n);
          }}
        }}
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      }});

      g.addEventListener("dblclick", (e) => {{
        e.stopPropagation();
        if (hasKids) diveInto(n);
      }});

      grip.addEventListener("mousedown", (e) => {{
        e.stopPropagation();
        const startX = e.clientX, startY = e.clientY;
        const origW = n.w, origH = n.h;
        function onMove(ev) {{
          n.w = Math.max(130, origW + (ev.clientX - startX) / scale);
          n.h = Math.max(58, origH + (ev.clientY - startY) / scale);
          rect.setAttribute("width", n.w); rect.setAttribute("height", n.h);
          fo.setAttribute("width", Math.max(n.w - 18, 40)); fo.setAttribute("height", Math.max(n.h - 29, 24));
          grip.setAttribute("d", `M ${{n.w - 14}} ${{n.h - 2}} L ${{n.w - 2}} ${{n.h - 14}} L ${{n.w - 2}} ${{n.h - 2}} Z`);
          renderEdges();
        }}
        function onUp() {{ window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); renderNodes(); }}
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      }});
    }}
  }}

  svg.addEventListener("mousedown", (e) => {{
    if (e.target !== svg) return;
    svg.style.cursor = "grabbing";
    const startX = e.clientX, startY = e.clientY;
    const origTx = tx, origTy = ty;
    function onMove(ev) {{
      tx = origTx + (ev.clientX - startX);
      ty = origTy + (ev.clientY - startY);
      applyTransform();
    }}
    function onUp() {{ svg.style.cursor = "grab"; window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); }}
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }});

  svg.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const newScale = Math.min(Math.max(scale * factor, 0.2), 3.0);
    tx = mx - (mx - tx) * (newScale / scale);
    ty = my - (my - ty) * (newScale / scale);
    scale = newScale;
    applyTransform();
  }}, {{ passive: false }});

  backBtn.onclick = () => {{
    if (navStack.length > 1) {{
      navStack.pop();
      loadLevel(navStack[navStack.length - 1].graph);
    }}
  }};
  document.getElementById("{uid}_zin").onclick = () => {{ scale = Math.min(scale * 1.2, 3.0); applyTransform(); }};
  document.getElementById("{uid}_zout").onclick = () => {{ scale = Math.max(scale * 0.82, 0.2); applyTransform(); }};
  document.getElementById("{uid}_fit").onclick = fitView;

  loadLevel(data);
}})();
</script>
"""


def build_full_module_diagram(
    title: str,
    module: nn.Module,
    forward_fn: Callable[[], Any],
    *,
    max_depth: int = 4,
    height_px: int = 460,
) -> str:
    """Automatically trace any standalone PyTorch module (e.g. ResNet-18, EfficientNet-B3, YOLO26, ConvNeXt)
    and render its full recursive click-to-drill-down interactive SVG explorer."""
    trace_map = trace_module_hierarchy(module, forward_fn)
    sub = build_drilldown_subgraph(module, "", trace_map, max_depth=max_depth)
    if sub is None:
        rec = trace_map.get("", {})
        nodes = [{
            "id": "root",
            "label": type(module).__name__,
            "sub": rec.get("out_shape", ""),
            "role": rec.get("role", "op"),
            "x": 40, "y": 40,
            "details": rec,
            "children": None,
        }]
        edges: list[tuple[str, str, str]] = []
    else:
        nodes = sub["nodes"]
        edges = sub["edges"]
    return render_interactive_svg_diagram(title, nodes, edges, height_px=height_px)


def _sanitize_cache_key(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_")


def get_or_render_diagram(
    cache_key: str,
    builder_fn: Callable[[], str],
    *,
    disk_cache_dir: str | Path | None = DEFAULT_DIAGRAM_CACHE_DIR,
    force_rebuild: bool = False,
) -> str:
    """Return cached interactive SVG HTML from RAM (or optional disk cache on D:), building once on miss.

    Why: shared backbone & module diagrams (ResNet-18, EfficientNet-B3, YOLO26, ConvNeXt, adapters)
    are reused across multiple chapters and notebooks; caching avoids repeating forward-hook traces.
    """
    full_key = f"{DIAGRAM_SCHEMA_VERSION}__{_sanitize_cache_key(cache_key)}"
    if not force_rebuild and full_key in DIAGRAM_MEMORY_CACHE:
        return _refresh_dom_uid(DIAGRAM_MEMORY_CACHE[full_key])

    disk_path = Path(disk_cache_dir) / f"{full_key}.html" if disk_cache_dir is not None else None
    if not force_rebuild and disk_path is not None and disk_path.is_file():
        cached_html = disk_path.read_text(encoding="utf-8")
        # Assign fresh DOM element IDs when re-embedding the same diagram twice in one notebook!
        cached_html = _refresh_dom_uid(cached_html)
        DIAGRAM_MEMORY_CACHE[full_key] = cached_html
        return cached_html

    rendered = builder_fn()
    DIAGRAM_MEMORY_CACHE[full_key] = rendered
    if disk_path is not None:
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        disk_path.write_text(rendered, encoding="utf-8")
    return rendered


def _refresh_dom_uid(html_str: str) -> str:
    """Replace arch_<hex> DOM IDs with a fresh UUID so the same cached diagram can appear multiple times."""
    match = re.search(r"arch_[0-9a-f]{10}", html_str)
    if not match:
        return html_str
    old_uid = match.group(0)
    new_uid = f"arch_{uuid.uuid4().hex[:10]}"
    return html_str.replace(old_uid, new_uid)
