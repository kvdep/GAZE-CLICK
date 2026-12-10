"""Self-contained interactive vector SVG architecture diagram renderer for Jupyter / VS Code.

Zero external CDN dependencies: renders crisp vector SVG with mouse-wheel zoom, canvas pan,
draggable layer nodes, live-rerouting arrows, and corner resize grips so text never overlaps.
"""
from __future__ import annotations

import json
import uuid
from typing import Any


ROLE_STYLES = {
    "io": {"fill": "#1e3a5f", "stroke": "#60a5fa", "badge": "#3b82f6", "tag": "IO"},
    "frozen": {"fill": "#27303f", "stroke": "#94a3b8", "badge": "#64748b", "tag": "FROZEN"},
    "trainable": {"fill": "#143d2e", "stroke": "#34d399", "badge": "#10b981", "tag": "TRAINABLE"},
    "adapter": {"fill": "#4a300d", "stroke": "#fbbf24", "badge": "#f59e0b", "tag": "ADAPTER"},
    "op": {"fill": "#2f2247", "stroke": "#c084fc", "badge": "#a855f7", "tag": "OP"},
}


def render_interactive_svg_diagram(
    title: str,
    nodes: list[dict[str, Any]],
    edges: list[tuple[str, str, str]],
    *,
    height_px: int = 440,
) -> str:
    """Return standalone HTML+SVG+JS for an interactive pan/zoom/drag/resize architecture graph.

    Each node dict requires: ``id``, ``label``, ``sub``, ``role`` ('io'|'frozen'|'trainable'|'adapter'|'op'),
    ``x``, ``y``, and optional ``w`` (default 195), ``h`` (default 68).
    Each edge is ``(src_id, dst_id, edge_label)``.
    """
    uid = f"arch_{uuid.uuid4().hex[:10]}"
    norm_nodes = []
    for n in nodes:
        role = n.get("role", "op")
        st = ROLE_STYLES.get(role, ROLE_STYLES["op"])
        norm_nodes.append({
            "id": str(n["id"]),
            "label": str(n["label"]),
            "sub": str(n.get("sub", "")),
            "role": role,
            "tag": str(n.get("tag", st["tag"])),
            "fill": st["fill"],
            "stroke": st["stroke"],
            "badge": st["badge"],
            "x": float(n["x"]),
            "y": float(n["y"]),
            "w": float(n.get("w", 200)),
            "h": float(n.get("h", 72)),
        })
    norm_edges = [{"src": str(a), "dst": str(b), "label": str(lbl)} for a, b, lbl in edges]
    payload = json.dumps({"nodes": norm_nodes, "edges": norm_edges}, ensure_ascii=False)

    return f"""
<div id="{uid}_wrap" style="border:1px solid #334155;border-radius:10px;background:#0f172a;color:#f8fafc;font-family:Segoe UI,Inter,Arial,sans-serif;margin:10px 0 14px 0;overflow:hidden;">
  <div style="display:flex;align-items:center;justify-content:space-between;padding:8px 12px;background:#1e293b;border-bottom:1px solid #334155;flex-wrap:wrap;gap:8px;">
    <div style="font-weight:700;font-size:14px;color:#f8fafc;">{title}</div>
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
      </defs>
      <g id="{uid}_viewport">
        <g id="{uid}_edges"></g>
        <g id="{uid}_nodes"></g>
      </g>
    </svg>
    <div style="position:absolute;bottom:6px;right:10px;font-size:11px;color:#94a3b8;background:rgba(15,23,42,0.82);padding:3px 7px;border-radius:4px;pointer-events:none;">
      Колесо: масштаб | Фон: сдвиг | Блок: перетащить | Угол блока ◢: размер
    </div>
  </div>
</div>
<script>
(function() {{
  const data = {payload};
  const svg = document.getElementById("{uid}_svg");
  const vp = document.getElementById("{uid}_viewport");
  const edgeLayer = document.getElementById("{uid}_edges");
  const nodeLayer = document.getElementById("{uid}_nodes");
  if (!svg || !vp) return;

  const NS = "http://www.w3.org/2000/svg";
  const nodeMap = new Map(data.nodes.map(n => [n.id, n]));
  let tx = 20, ty = 20, scale = 1.0;

  function applyTransform() {{
    vp.setAttribute("transform", `translate(${{tx}},${{ty}}) scale(${{scale}})`);
  }}

  function fitView() {{
    if (!data.nodes.length) return;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of data.nodes) {{
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + n.w);
      maxY = Math.max(maxY, n.y + n.h);
    }}
    const rect = svg.getBoundingClientRect();
    const cw = Math.max(rect.width || 900, 300);
    const ch = Math.max(rect.height || {int(height_px)}, 200);
    const pad = 28;
    const gw = Math.max(maxX - minX, 1);
    const gh = Math.max(maxY - minY, 1);
    scale = Math.min((cw - pad * 2) / gw, (ch - pad * 2) / gh, 1.25);
    tx = (cw - gw * scale) / 2 - minX * scale;
    ty = (ch - gh * scale) / 2 - minY * scale;
    applyTransform();
  }}

  function el(tag, attrs = {{}}) {{
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  }}

  function edgePath(a, b) {{
    const ax = a.x + a.w / 2, ay = a.y + a.h / 2;
    const bx = b.x + b.w / 2, by = b.y + b.h / 2;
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
    return {{
      d: `M ${{x1}} ${{y1}} C ${{cx1}} ${{cy1}}, ${{cx2}} ${{cy2}}, ${{x2}} ${{y2}}`,
      mx: (x1 + x2) / 2,
      my: (y1 + y2) / 2 - 5,
    }};
  }}

  function renderEdges() {{
    edgeLayer.innerHTML = "";
    for (const ed of data.edges) {{
      const a = nodeMap.get(ed.src), b = nodeMap.get(ed.dst);
      if (!a || !b) continue;
      const p = edgePath(a, b);
      edgeLayer.appendChild(el("path", {{
        d: p.d, fill: "none", stroke: "#94a3b8", "stroke-width": "2",
        "marker-end": "url(#{uid}_arrow)",
      }}));
      if (ed.label) {{
        const t = el("text", {{
          x: p.mx, y: p.my, "text-anchor": "middle", "font-size": "10.5",
          fill: "#e2e8f0", stroke: "#0f172a", "stroke-width": "3", "paint-order": "stroke",
        }});
        t.textContent = ed.label;
        edgeLayer.appendChild(t);
      }}
    }}
  }}

  function renderNodes() {{
    nodeLayer.innerHTML = "";
    for (const n of data.nodes) {{
      const g = el("g", {{ transform: `translate(${{n.x}},${{n.y}})`, style: "cursor:move;" }});
      const rect = el("rect", {{
        x: 0, y: 0, width: n.w, height: n.h, rx: 8, ry: 8,
        fill: n.fill, stroke: n.stroke, "stroke-width": "2",
      }});
      const badge = el("rect", {{
        x: 8, y: 7, width: Math.max(42, n.tag.length * 6.5 + 10), height: 15, rx: 4,
        fill: n.badge,
      }});
      const badgeText = el("text", {{
        x: 13, y: 17.5, "font-size": "9.5", "font-weight": "700", fill: "#0f172a",
      }});
      badgeText.textContent = n.tag;

      const fo = el("foreignObject", {{ x: 8, y: 24, width: Math.max(n.w - 18, 40), height: Math.max(n.h - 28, 24) }});
      const div = document.createElement("div");
      div.style.cssText = "color:#f8fafc;font-size:12px;line-height:1.25;word-wrap:break-word;overflow:hidden;pointer-events:none;";
      div.innerHTML = `<div style="font-weight:700;">${{n.label}}</div><div style="font-size:10.5px;color:#cbd5e1;margin-top:2px;">${{n.sub}}</div>`;
      fo.appendChild(div);

      // Resize corner handle
      const grip = el("path", {{
        d: `M ${{n.w - 14}} ${{n.h - 2}} L ${{n.w - 2}} ${{n.h - 14}} L ${{n.w - 2}} ${{n.h - 2}} Z`,
        fill: n.stroke, style: "cursor:nwse-resize;opacity:0.85;",
      }});

      g.appendChild(rect); g.appendChild(badge); g.appendChild(badgeText); g.appendChild(fo); g.appendChild(grip);
      nodeLayer.appendChild(g);

      g.addEventListener("mousedown", (e) => {{
        if (e.target === grip) return;
        e.stopPropagation();
        const startX = e.clientX, startY = e.clientY;
        const origX = n.x, origY = n.y;
        function onMove(ev) {{
          n.x = origX + (ev.clientX - startX) / scale;
          n.y = origY + (ev.clientY - startY) / scale;
          g.setAttribute("transform", `translate(${{n.x}},${{n.y}})`);
          renderEdges();
        }}
        function onUp() {{ window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); }}
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      }});

      grip.addEventListener("mousedown", (e) => {{
        e.stopPropagation();
        const startX = e.clientX, startY = e.clientY;
        const origW = n.w, origH = n.h;
        function onMove(ev) {{
          n.w = Math.max(120, origW + (ev.clientX - startX) / scale);
          n.h = Math.max(54, origH + (ev.clientY - startY) / scale);
          rect.setAttribute("width", n.w); rect.setAttribute("height", n.h);
          fo.setAttribute("width", Math.max(n.w - 18, 40)); fo.setAttribute("height", Math.max(n.h - 28, 24));
          grip.setAttribute("d", `M ${{n.w - 14}} ${{n.h - 2}} L ${{n.w - 2}} ${{n.h - 14}} L ${{n.w - 2}} ${{n.h - 2}} Z`);
          renderEdges();
        }}
        function onUp() {{ window.removeEventListener("mousemove", onMove); window.removeEventListener("mouseup", onUp); }}
        window.addEventListener("mousemove", onMove);
        window.addEventListener("mouseup", onUp);
      }});
    }}
  }}

  // Canvas pan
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

  // Wheel zoom centered at cursor
  svg.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    const newScale = Math.min(Math.max(scale * factor, 0.25), 3.0);
    tx = mx - (mx - tx) * (newScale / scale);
    ty = my - (my - ty) * (newScale / scale);
    scale = newScale;
    applyTransform();
  }}, {{ passive: false }});

  document.getElementById("{uid}_zin").onclick = () => {{ scale = Math.min(scale * 1.2, 3.0); applyTransform(); }};
  document.getElementById("{uid}_zout").onclick = () => {{ scale = Math.max(scale * 0.82, 0.25); applyTransform(); }};
  document.getElementById("{uid}_fit").onclick = fitView;

  renderNodes();
  renderEdges();
  setTimeout(fitView, 30);
}})();
</script>
"""
