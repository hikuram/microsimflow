from __future__ import annotations

import base64
import gzip
import html as html_lib
import json
from typing import Iterable

import numpy as np

MAX_WEBGL_PHASES = 16


def _hex_to_rgb01(hex_color: str) -> list[float]:
    h = hex_color.lstrip("#")
    return [
        round(int(h[0:2], 16) / 255.0, 4),
        round(int(h[2:4], 16) / 255.0, 4),
        round(int(h[4:6], 16) / 255.0, 4),
    ]


def encode_voxel_grid_gzip_b64(final_grid: np.ndarray, compresslevel: int = 4) -> tuple[str, int]:
    """Gzip + Base64 encode a uint8 (nz, ny, nx) voxel array for direct WebGL2 3D texture upload."""
    arr = np.ascontiguousarray(final_grid, dtype=np.uint8)
    gz_bytes = gzip.compress(arr.tobytes(order="C"), compresslevel=compresslevel)
    return base64.b64encode(gz_bytes).decode("ascii"), len(gz_bytes)


def build_webgl2_voxel_html(
    grid_gz_b64: str,
    nz: int,
    ny: int,
    nx: int,
    *,
    present_phases: Iterable[int],
    selected_phases: Iterable[int],
    phase_colors: dict[int, str],
    phase_labels: dict[int, str],
    filler_opacity: float = 1.0,
    interface_opacity: float = 0.65,
    matrix_opacity: float = 0.25,
    voxel_edge_mode: str = "Crease (90°)",
    voxel_edge_tone: str = "Soft (Bright)",
    enable_ao: bool = True,
    show_rve_box: bool = True,
    slice_overlay: tuple[str, int] | None = None,
    camera_preset: str = "Isometric (Z up)",
    initial_clip: tuple[int, int, int, int, int, int] | None = None,
    initial_theme: str = "auto",
    storage_key: str = "",
    title: str = "microsimflow 3D Voxel Viewer",
    subtitle: str = "",
    standalone: bool = False,
    viewport_height_px: int = 680,
) -> str:
    """
    Build a 100% self-contained, zero-dependency WebGL2 3D-texture DDA voxel viewer.
    Works identically inside st.iframe and as an offline standalone HTML export.
    """
    all_ids = {int(p) for p in present_phases}
    present_list = sorted(pid for pid in all_ids if 0 <= pid < MAX_WEBGL_PHASES)
    hidden = sorted(all_ids.difference(present_list))
    if standalone and hidden:
        subtitle += f" | Warning: WebGL2 cannot display phase IDs {hidden}."
    selected_set = {int(p) for p in selected_phases}

    colors_rgb: list[list[float]] = [[0.5, 0.5, 0.5] for _ in range(MAX_WEBGL_PHASES)]
    opacities: list[float] = [0.0 for _ in range(MAX_WEBGL_PHASES)]
    default_opacities: list[float] = [1.0 for _ in range(MAX_WEBGL_PHASES)]

    phase_ui_items: list[dict[str, object]] = []
    for pid in present_list:
        hex_c = phase_colors.get(pid, "#f97316")
        colors_rgb[pid] = _hex_to_rgb01(hex_c)
        if pid >= 4:
            base_op = float(filler_opacity)
        elif pid in (2, 3):
            base_op = float(interface_opacity)
        else:
            base_op = float(matrix_opacity)
        default_opacities[pid] = base_op
        opacities[pid] = base_op if pid in selected_set else 0.0
        phase_ui_items.append(
            {
                "id": pid,
                "label": phase_labels.get(pid, f"Phase {pid}"),
                "color": hex_c,
                "visible": pid in selected_set,
                "opacity": round(base_op, 2),
            }
        )

    edge_mode_map = {
        "Off": 0,
        "Crease (90°)": 1,
        "All voxels": 2,
    }
    edge_tone_map = {
        "Soft (Bright)": 0,
        "Highlight (Light)": 1,
        "Crisp (Dark)": 2,
    }
    cam_preset_map = {
        "Isometric (Z up)": "iso",
        "Top (XY)": "top",
        "Front (XZ)": "front",
        "Side (YZ)": "side",
    }

    if initial_clip is not None:
        z0, z1, y0, y1, x0, x1 = initial_clip
        clip_min = [int(x0), int(y0), int(z0)]
        clip_max = [int(x1), int(y1), int(z1)]
    else:
        clip_min = [0, 0, 0]
        clip_max = [int(nx), int(ny), int(nz)]

    slice_axis_id = -1
    slice_pos_val = 0.0
    if slice_overlay is not None:
        ax_name, sl_idx = slice_overlay
        ax_upper = str(ax_name).upper()
        slice_axis_id = {"X": 0, "Y": 1, "Z": 2}.get(ax_upper, -1)
        slice_pos_val = float(sl_idx) + 0.5

    theme_norm = str(initial_theme or "auto").strip().lower()
    if theme_norm not in ("light", "dark", "auto"):
        theme_norm = "auto"

    config_payload = {
        "dims": [int(nx), int(ny), int(nz)],
        "colors": colors_rgb,
        "opacities": opacities,
        "defaultOpacities": default_opacities,
        "phases": phase_ui_items,
        "edgeMode": edge_mode_map.get(voxel_edge_mode, 1),
        "edgeTone": edge_tone_map.get(voxel_edge_tone, 0),
        "enableAO": bool(enable_ao),
        "showBox": bool(show_rve_box),
        "sliceAxis": slice_axis_id,
        "slicePos": slice_pos_val,
        "cameraPreset": cam_preset_map.get(camera_preset, "iso"),
        "clipMin": clip_min,
        "clipMax": clip_max,
        "initialTheme": theme_norm,
        "storageKey": "" if standalone else str(storage_key or ""),
        "standalone": bool(standalone),
    }

    cfg_json = json.dumps(config_payload, separators=(",", ":"))
    safe_title = html_lib.escape(title)
    safe_sub = html_lib.escape(subtitle)
    body_class = ' class="dark"' if theme_norm == "dark" else ""

    if standalone:
        header_html = f"""
    <div class="header">
      <div class="title-block">
        <h1>{safe_title}</h1>
        <p>{safe_sub}</p>
      </div>
      <div class="header-actions">
        <button class="btn" id="btnTheme">Dark / Light</button>
        <button class="btn" id="btnSnap">Save PNG</button>
      </div>
    </div>
"""
        page_pad = "12px 16px 16px 16px"
        frame_height_css = "flex: 1 1 auto; height: calc(100vh - 155px); min-height: 760px;"
        body_min_h = "100vh"
    else:
        header_html = ""
        page_pad = "2px"
        canvas_h = max(420, int(viewport_height_px) - 54)
        frame_height_css = f"height: {canvas_h}px;"
        body_min_h = "100%"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --panel: #ffffff;
    --text: #0f172a;
    --muted: #475569;
    --border: #64748b;
    --subtle-border: rgba(100, 116, 139, 0.35);
    --btn-bg: rgba(148, 163, 184, 0.14);
    --btn-active: #0284c7;
    --btn-active-text: #ffffff;
  }}
  body.dark {{
    --bg: #0e1117;
    --panel: #1a1f2b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #64748b;
    --subtle-border: rgba(148, 163, 184, 0.30);
    --btn-bg: rgba(148, 163, 184, 0.18);
    --btn-active: #38bdf8;
    --btn-active-text: #0f172a;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    user-select: none;
    overflow: hidden;
  }}
  .page {{
    display: flex;
    flex-direction: column;
    min-height: {body_min_h};
    padding: {page_pad};
    box-sizing: border-box;
    gap: 8px;
  }}
  .header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 16px;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid var(--subtle-border);
    border-radius: 10px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 1.02rem;
    font-weight: 600;
  }}
  .title-block p {{
    margin: 2px 0 0 0;
    font-size: 0.80rem;
    color: var(--muted);
  }}
  .header-actions {{
    display: flex;
    gap: 8px;
    align-items: center;
  }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px 10px;
    padding: 5px 10px;
    background: var(--panel);
    border: 1px solid var(--subtle-border);
    border-radius: 8px;
    font-size: 0.78rem;
  }}
  .tb-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px;
  }}
  .tb-label {{
    color: var(--muted);
    font-weight: 600;
    margin-right: 2px;
    font-size: 0.75rem;
  }}
  .btn {{
    padding: 3px 8px;
    border-radius: 5px;
    border: 1px solid var(--subtle-border);
    background: var(--btn-bg);
    color: var(--text);
    cursor: pointer;
    font-size: 0.75rem;
    line-height: 1.3;
  }}
  .btn:hover {{
    filter: brightness(0.94);
  }}
  .btn.active {{
    background: var(--btn-active);
    color: var(--btn-active-text);
    border-color: transparent;
    font-weight: 600;
  }}
  .viewport-frame {{
    position: relative;
    width: 100%;
    {frame_height_css}
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: var(--bg);
    box-sizing: border-box;
  }}
  #glcanvas {{
    display: block;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  #glcanvas:active {{
    cursor: grabbing;
  }}
  #gizmoCanvas {{
    position: absolute;
    top: 10px;
    left: 10px;
    width: 90px;
    height: 90px;
    cursor: pointer;
    z-index: 4;
  }}
  .hud-badge {{
    position: absolute;
    left: 10px;
    bottom: 10px;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.72);
    color: #f8fafc;
    font-size: 0.72rem;
    pointer-events: none;
    backdrop-filter: blur(4px);
    z-index: 3;
  }}
  .hud-help {{
    position: absolute;
    right: 10px;
    bottom: 10px;
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(15, 23, 42, 0.62);
    color: #e2e8f0;
    font-size: 0.70rem;
    pointer-events: none;
    z-index: 3;
  }}
  .drawer {{
    position: absolute;
    top: 10px;
    right: 10px;
    width: 256px;
    max-height: calc(100% - 56px);
    overflow-y: auto;
    padding: 10px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--subtle-border);
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.22);
    font-size: 0.76rem;
    display: none;
    z-index: 5;
  }}
  .drawer.open {{
    display: block;
  }}
  .drawer-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 0 0 8px 0;
    padding-bottom: 4px;
    border-bottom: 1px solid var(--subtle-border);
  }}
  .drawer-header h4 {{
    margin: 0;
    font-size: 0.80rem;
    color: var(--text);
  }}
  .drawer-close {{
    width: 22px;
    height: 22px;
    border-radius: 5px;
    border: 1px solid var(--subtle-border);
    background: var(--btn-bg);
    color: var(--text);
    cursor: pointer;
    font-size: 0.95rem;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 0;
  }}
  .drawer-close:hover {{
    background: var(--btn-active);
    color: var(--btn-active-text);
    border-color: transparent;
  }}
  .drawer h4.subhead {{
    margin: 10px 0 6px 0;
    font-size: 0.77rem;
    color: var(--muted);
    border-bottom: 1px solid var(--subtle-border);
    padding-bottom: 3px;
  }}
  .drawer-footer {{
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid var(--subtle-border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }}
  .phase-row {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 5px;
  }}
  .swatch {{
    width: 11px;
    height: 11px;
    border-radius: 2px;
    flex: 0 0 11px;
    border: 1px solid rgba(100, 116, 139, 0.5);
  }}
  .phase-row label {{
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .phase-row input[type="range"] {{
    width: 66px;
  }}
  .clip-row {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
  }}
  .clip-row span {{
    width: 48px;
    color: var(--muted);
    font-size: 0.72rem;
  }}
  .clip-row input[type="range"] {{
    flex: 1 1 auto;
  }}
  .error-box {{
    position: absolute;
    inset: 0;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
    text-align: center;
    background: var(--panel);
    color: #ef4444;
    font-size: 0.9rem;
    z-index: 10;
  }}
</style>
</head>
<body{body_class}>
  <div class="page">
    {header_html}
    <div class="toolbar">
      <div class="tb-group">
        <span class="tb-label">Cam:</span>
        <button class="btn" data-cam="iso">Iso</button>
        <button class="btn" data-cam="top">Top</button>
        <button class="btn" data-cam="front">Front</button>
        <button class="btn" data-cam="side">Side</button>
      </div>
      <div class="tb-group">
        <span class="tb-label">Edges:</span>
        <button class="btn" data-edge="1">Crease</button>
        <button class="btn" data-edge="2">All</button>
        <button class="btn" data-edge="0">Off</button>
      </div>
      <div class="tb-group">
        <span class="tb-label">Tone:</span>
        <button class="btn" data-tone="0">Soft</button>
        <button class="btn" data-tone="1">Light</button>
        <button class="btn" data-tone="2">Dark</button>
      </div>
      <div class="tb-group">
        <button class="btn" id="btnAO">AO</button>
        <button class="btn" id="btnBox">Box</button>
        <button class="btn" id="btnPanel">Phases &amp; Clip</button>
        <button class="btn" id="btnThemeInline" title="Toggle Light / Dark background">BG</button>
        <button class="btn" id="btnSnapInline" title="Save current 3D view as PNG">PNG</button>
      </div>
    </div>

    <div class="viewport-frame">
      <canvas id="glcanvas"></canvas>
      <canvas id="gizmoCanvas" title="XYZ orientation gizmo (click an axis tip to snap view)"></canvas>
      <div class="drawer" id="controlDrawer">
        <div class="drawer-header">
          <h4>Phases &amp; Opacity</h4>
          <button class="drawer-close" id="btnCloseDrawer" title="Close panel (Esc)">&times;</button>
        </div>
        <div id="phaseControls"></div>
        <h4 class="subhead">Live XYZ Clip (GPU)</h4>
        <div class="clip-row"><span>X max</span><input type="range" id="clipX" /><span id="clipXVal" style="width:28px;text-align:right;"></span></div>
        <div class="clip-row"><span>Y max</span><input type="range" id="clipY" /><span id="clipYVal" style="width:28px;text-align:right;"></span></div>
        <div class="clip-row"><span>Z max</span><input type="range" id="clipZ" /><span id="clipZVal" style="width:28px;text-align:right;"></span></div>
        <div class="drawer-footer">
          <button class="btn" id="btnResetClip">Reset Clip</button>
          <button class="btn active" id="btnDoneDrawer">Done</button>
        </div>
      </div>
      <div class="hud-badge" id="hudStatus">Loading 3D voxel grid...</div>
      <div class="hud-help">Left-drag: Orbit &bull; Right/Shift-drag: Pan &bull; Wheel: Zoom &bull; Click gizmo: Snap &bull; Dbl-click: Reset</div>
      <div class="error-box" id="errorBox"></div>
    </div>
  </div>

<script>
(function() {{
  const canvas = document.getElementById("glcanvas");
  const gizmoCanvas = document.getElementById("gizmoCanvas");
  const gizmoCtx = gizmoCanvas ? gizmoCanvas.getContext("2d") : null;
  const hudStatus = document.getElementById("hudStatus");
  const errorBox = document.getElementById("errorBox");
  const drawer = document.getElementById("controlDrawer");

  function showError(msg) {{
    if (errorBox) {{
      errorBox.textContent = msg;
      errorBox.style.display = "flex";
    }}
    if (hudStatus) {{
      hudStatus.textContent = "Error";
    }}
    console.error("[microsimflow WebGL2]", msg);
  }}

  window.addEventListener("error", (ev) => {{
    showError("JS Error: " + (ev.message || String(ev.error || "Unknown error")));
  }});
  window.addEventListener("unhandledrejection", (ev) => {{
    showError("Async Error: " + String(ev.reason || "Unhandled promise rejection"));
  }});

  try {{
  const CFG = {cfg_json};
  const GRID_GZ_B64 = "{grid_gz_b64}";

  function detectInitialDarkTheme() {{
    if (CFG.initialTheme === "dark") return true;
    if (CFG.initialTheme === "light") return false;
    // Try inspecting same-origin Streamlit parent document background
    try {{
      if (window.parent && window.parent !== window && window.parent.document) {{
        const pDoc = window.parent.document;
        const el = pDoc.querySelector('[data-testid="stAppViewContainer"]') || pDoc.body;
        if (el) {{
          const bg = window.parent.getComputedStyle(el).backgroundColor;
          const m = bg && bg.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)(?:,\\s*([\\d.]+))?\\)/);
          if (m && (m[4] === undefined || parseFloat(m[4]) > 0.1)) {{
            const lum = 0.2126 * Number(m[1]) + 0.7152 * Number(m[2]) + 0.0722 * Number(m[3]);
            return lum < 128;
          }}
        }}
      }}
    }} catch (_e) {{
      // Cross-origin parent iframe; fall through to media query
    }}
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {{
      return true;
    }}
    return false;
  }}

  const gl = canvas.getContext("webgl2", {{
    antialias: false,
    alpha: false,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance"
  }});
  if (!gl) {{
    showError("WebGL2 is not supported by this browser/GPU context. Switch to Plotly Smooth or Voxel (Box) style.");
    return;
  }}

  canvas.addEventListener("webglcontextlost", (e) => {{
    e.preventDefault();
    showError("WebGL2 context was lost by the browser GPU driver. Reload or switch view to recover.");
  }}, false);

  const VS_SRC = `#version 300 es
  in vec2 aPos;
  out vec2 vUv;
  void main() {{
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }}`;

  const FS_SRC = `#version 300 es
  precision highp float;
  precision highp int;
  precision highp usampler3D;

  in vec2 vUv;
  out vec4 outColor;

  uniform usampler3D uGrid;
  uniform ivec3 uDims;
  uniform ivec3 uClipMin;
  uniform ivec3 uClipMax;
  uniform vec2 uResolution;
  uniform vec3 uCamPos;
  uniform vec3 uCamRight;
  uniform vec3 uCamUp;
  uniform vec3 uCamFwd;
  uniform float uTanHalfFov;
  uniform vec3 uBgColor;
  uniform vec3 uBoxLineColor;

  uniform vec3 uPhaseColor[16];
  uniform float uPhaseOpacity[16];
  uniform int uEdgeMode;   // 0: Off, 1: Crease (90 deg), 2: All voxels
  uniform int uEdgeTone;   // 0: Soft (Bright), 1: Highlight (Light), 2: Crisp (Dark)
  uniform int uEnableAO;   // 0 / 1
  uniform int uShowBox;    // 0 / 1
  uniform int uSliceAxis;  // -1: None, 0: X, 1: Y, 2: Z
  uniform float uSlicePos;
  uniform int uMaxSteps;

  bool inClip(ivec3 c) {{
    return all(greaterThanEqual(c, uClipMin)) && all(lessThan(c, uClipMax));
  }}

  uint samplePhase(ivec3 c) {{
    if (!inClip(c)) return 255u;
    uint pid = texelFetch(uGrid, c, 0).r;
    return pid < 16u ? pid : 15u;
  }}

  bool isVisibleAt(ivec3 c) {{
    uint pid = samplePhase(c);
    return (pid < 16u) && (uPhaseOpacity[int(pid)] > 0.001);
  }}

  bool isSamePhaseAt(ivec3 c, uint refPid) {{
    return samplePhase(c) == refPid;
  }}

  vec3 shadeDirectional(vec3 baseCol, ivec3 n) {{
    float fac = 0.94;
    float lift = 0.03;
    if (n.z > 0) {{ fac = 1.00; lift = 0.28; }}
    else if (n.z < 0) {{ fac = 0.78; lift = 0.00; }}
    else if (n.y > 0) {{ fac = 0.89; lift = 0.03; }}
    else if (n.y < 0) {{ fac = 1.00; lift = 0.09; }}
    else if (n.x > 0) {{ fac = 0.96; lift = 0.03; }}
    else if (n.x < 0) {{ fac = 0.84; lift = 0.01; }}
    vec3 c = baseCol * fac;
    return mix(c, vec3(1.0), lift);
  }}

  vec3 computeEdgeColor(vec3 baseCol) {{
    if (uEdgeTone == 1) {{
      return mix(baseCol, vec3(1.0), 0.56);
    }} else if (uEdgeTone == 2) {{
      return baseCol * 0.44;
    }}
    return mix(baseCol * 0.76, vec3(1.0), 0.12);
  }}

  float computeCornerAO(bool s1, bool s2, bool corner) {{
    if (s1 && s2) return 0.66;
    float occ = (s1 ? 1.0 : 0.0) + (s2 ? 1.0 : 0.0) + (corner ? 1.0 : 0.0);
    return 1.0 - 0.10 * occ;
  }}

  vec3 shadeVoxelSurface(ivec3 cell, uint pid, ivec3 n, vec3 hitPos, float tHit, float opacity) {{
    vec3 baseCol = uPhaseColor[int(pid)];
    vec3 col = shadeDirectional(baseCol, n);

    ivec3 tU, tV;
    if (n.x != 0) {{ tU = ivec3(0, 1, 0); tV = ivec3(0, 0, 1); }}
    else if (n.y != 0) {{ tU = ivec3(1, 0, 0); tV = ivec3(0, 0, 1); }}
    else {{ tU = ivec3(1, 0, 0); tV = ivec3(0, 1, 0); }}

    vec3 lp = clamp(hitPos - vec3(cell), 0.0, 1.0);
    float u = dot(lp, vec3(tU));
    float v = dot(lp, vec3(tV));

    ivec3 front = cell + n;
    bool sU0 = false, sU1 = false, sV0 = false, sV1 = false;
    bool needNeighbors = (uEnableAO == 1) || (uEdgeMode == 1 && opacity >= 0.45);
    if (needNeighbors) {{
      sU0 = isVisibleAt(front - tU);
      sU1 = isVisibleAt(front + tU);
      sV0 = isVisibleAt(front - tV);
      sV1 = isVisibleAt(front + tV);
    }}

    if (uEnableAO == 1) {{
      bool c00 = isVisibleAt(front - tU - tV);
      bool c10 = isVisibleAt(front + tU - tV);
      bool c01 = isVisibleAt(front - tU + tV);
      bool c11 = isVisibleAt(front + tU + tV);
      float ao00 = computeCornerAO(sU0, sV0, c00);
      float ao10 = computeCornerAO(sU1, sV0, c10);
      float ao01 = computeCornerAO(sU0, sV1, c01);
      float ao11 = computeCornerAO(sU1, sV1, c11);
      float ao = mix(mix(ao00, ao10, u), mix(ao01, ao11, u), v);
      col *= ao;
    }}

    if (uEdgeMode > 0 && opacity >= 0.45) {{
      float pxSize = max(1e-5, (2.0 * tHit * uTanHalfFov) / uResolution.y);
      float distFade = 1.0 - smoothstep(0.14, 0.55, pxSize);
      if (distFade > 0.01) {{
        bool eU0 = (uEdgeMode == 2) || !isSamePhaseAt(cell - tU, pid) || sU0;
        bool eU1 = (uEdgeMode == 2) || !isSamePhaseAt(cell + tU, pid) || sU1;
        bool eV0 = (uEdgeMode == 2) || !isSamePhaseAt(cell - tV, pid) || sV0;
        bool eV1 = (uEdgeMode == 2) || !isSamePhaseAt(cell + tV, pid) || sV1;

        float dEdge = 1e6;
        if (eU0) dEdge = min(dEdge, u);
        if (eU1) dEdge = min(dEdge, 1.0 - u);
        if (eV0) dEdge = min(dEdge, v);
        if (eV1) dEdge = min(dEdge, 1.0 - v);

        float edgePx = dEdge / pxSize;
        float lineW = (uEdgeTone == 2) ? 1.25 : 1.05;
        float edgeAlpha = (1.0 - smoothstep(lineW - 0.45, lineW + 0.55, edgePx)) * distFade;
        float edgeStrength = (uEdgeTone == 0) ? 0.62 : ((uEdgeTone == 1) ? 0.72 : 0.85);
        col = mix(col, computeEdgeColor(baseCol), edgeAlpha * edgeStrength);
      }}
    }}

    return clamp(col, 0.0, 1.0);
  }}

  float boxEdgeAlphaAt(vec3 p, vec3 bMin, vec3 bMax, float tDist) {{
    vec3 dMin = abs(p - bMin);
    vec3 dMax = abs(p - bMax);
    vec3 d = min(dMin, dMax);
    float m2 = max(min(d.x, d.y), min(max(d.x, d.y), d.z));
    float pxSize = max(1e-5, (2.0 * tDist * uTanHalfFov) / uResolution.y);
    float edgePx = m2 / pxSize;
    return 1.0 - smoothstep(0.65, 1.45, edgePx);
  }}

  void main() {{
    vec2 ndc = vUv * 2.0 - 1.0;
    float aspect = uResolution.x / max(1.0, uResolution.y);
    vec3 ro = uCamPos;
    vec3 rd = normalize(uCamFwd + ndc.x * aspect * uTanHalfFov * uCamRight + ndc.y * uTanHalfFov * uCamUp);

    vec3 safeRd = vec3(
      abs(rd.x) < 1e-7 ? (rd.x < 0.0 ? -1e-7 : 1e-7) : rd.x,
      abs(rd.y) < 1e-7 ? (rd.y < 0.0 ? -1e-7 : 1e-7) : rd.y,
      abs(rd.z) < 1e-7 ? (rd.z < 0.0 ? -1e-7 : 1e-7) : rd.z
    );
    vec3 invRd = 1.0 / safeRd;

    vec3 rveMin = vec3(0.0);
    vec3 rveMax = vec3(uDims);

    float tBoxFront = 1e20;
    float aBoxFront = 0.0;
    float tBoxBack = 1e20;
    float aBoxBack = 0.0;
    if (uShowBox == 1) {{
      vec3 rt0 = (rveMin - ro) * invRd;
      vec3 rt1 = (rveMax - ro) * invRd;
      vec3 rtMin = min(rt0, rt1);
      vec3 rtMax = max(rt0, rt1);
      float rEnter = max(max(rtMin.x, rtMin.y), rtMin.z);
      float rExit  = min(min(rtMax.x, rtMax.y), rtMax.z);
      if (rExit > max(rEnter, 0.0)) {{
        if (rEnter > 0.0) {{
          tBoxFront = rEnter;
          aBoxFront = boxEdgeAlphaAt(ro + rd * rEnter, rveMin, rveMax, rEnter);
        }}
        tBoxBack = rExit;
        aBoxBack = boxEdgeAlphaAt(ro + rd * rExit, rveMin, rveMax, rExit);
      }}
    }}

    float tSlice = 1e20;
    float sliceAlpha = 0.0;
    vec3 sliceColor = vec3(0.22, 0.74, 0.97);
    if (uSliceAxis >= 0) {{
      float denom = (uSliceAxis == 0) ? safeRd.x : ((uSliceAxis == 1) ? safeRd.y : safeRd.z);
      float orig  = (uSliceAxis == 0) ? ro.x : ((uSliceAxis == 1) ? ro.y : ro.z);
      float ts = (uSlicePos - orig) / denom;
      if (ts > 0.0) {{
        vec3 sp = ro + rd * ts;
        if (all(greaterThanEqual(sp, rveMin - vec3(0.01))) && all(lessThanEqual(sp, rveMax + vec3(0.01)))) {{
          tSlice = ts;
          float pxSize = max(1e-5, (2.0 * ts * uTanHalfFov) / uResolution.y);
          float dBorder;
          if (uSliceAxis == 0) {{
            dBorder = min(min(sp.y, rveMax.y - sp.y), min(sp.z, rveMax.z - sp.z));
          }} else if (uSliceAxis == 1) {{
            dBorder = min(min(sp.x, rveMax.x - sp.x), min(sp.z, rveMax.z - sp.z));
          }} else {{
            dBorder = min(min(sp.x, rveMax.x - sp.x), min(sp.y, rveMax.y - sp.y));
          }}
          float borderA = 1.0 - smoothstep(0.9, 1.9, dBorder / pxSize);
          sliceColor = mix(vec3(0.22, 0.74, 0.97), vec3(0.01, 0.52, 0.78), borderA);
          sliceAlpha = max(0.14, borderA * 0.92);
        }}
      }}
    }}

    vec3 cMin = vec3(uClipMin);
    vec3 cMax = vec3(uClipMax);
    vec3 t0 = (cMin - ro) * invRd;
    vec3 t1 = (cMax - ro) * invRd;
    vec3 tMinV = min(t0, t1);
    vec3 tMaxV = max(t0, t1);
    float tEnter = max(max(tMinV.x, tMinV.y), tMinV.z);
    float tExit  = min(min(tMaxV.x, tMaxV.y), tMaxV.z);

    vec3 accumCol = vec3(0.0);
    float accumAlpha = 0.0;
    bool sliceComposited = false;
    bool frontBoxComposited = false;

    if (tExit > max(tEnter, 0.0)) {{
      float tCurr = max(tEnter, 0.0);
      ivec3 curNormal;
      if (tEnter > 0.0) {{
        if (tMinV.x >= tMinV.y && tMinV.x >= tMinV.z) curNormal = ivec3(rd.x > 0.0 ? -1 : 1, 0, 0);
        else if (tMinV.y >= tMinV.z) curNormal = ivec3(0, rd.y > 0.0 ? -1 : 1, 0);
        else curNormal = ivec3(0, 0, rd.z > 0.0 ? -1 : 1);
      }} else {{
        vec3 ar = abs(rd);
        if (ar.x >= ar.y && ar.x >= ar.z) curNormal = ivec3(rd.x > 0.0 ? -1 : 1, 0, 0);
        else if (ar.y >= ar.z) curNormal = ivec3(0, rd.y > 0.0 ? -1 : 1, 0);
        else curNormal = ivec3(0, 0, rd.z > 0.0 ? -1 : 1);
      }}

      vec3 pStart = ro + rd * (tCurr + 1e-4);
      ivec3 cell = clamp(ivec3(floor(pStart)), uClipMin, uClipMax - ivec3(1));
      ivec3 stepDir = ivec3(rd.x >= 0.0 ? 1 : -1, rd.y >= 0.0 ? 1 : -1, rd.z >= 0.0 ? 1 : -1);
      vec3 nextB = vec3(cell) + vec3(
        stepDir.x > 0 ? 1.0 : 0.0,
        stepDir.y > 0 ? 1.0 : 0.0,
        stepDir.z > 0 ? 1.0 : 0.0
      );
      vec3 tMax = (nextB - ro) * invRd;
      vec3 tDelta = abs(invRd);

      uint prevPid = 255u;

      for (int i = 0; i < 1600; i++) {{
        if (i >= uMaxSteps) break;

        if (!frontBoxComposited && aBoxFront > 0.01 && tBoxFront <= tCurr + 0.05) {{
          float a = aBoxFront * 0.85;
          accumCol += (1.0 - accumAlpha) * a * uBoxLineColor;
          accumAlpha += (1.0 - accumAlpha) * a;
          frontBoxComposited = true;
        }}
        if (!sliceComposited && sliceAlpha > 0.001 && tSlice <= tCurr) {{
          accumCol += (1.0 - accumAlpha) * sliceAlpha * sliceColor;
          accumAlpha += (1.0 - accumAlpha) * sliceAlpha;
          sliceComposited = true;
        }}

        uint pid = texelFetch(uGrid, cell, 0).r;
        if (pid < 16u) {{
          float op = uPhaseOpacity[int(pid)];
          if (op > 0.001 && pid != prevPid) {{
            vec3 hitPos = ro + rd * tCurr;
            vec3 shaded = shadeVoxelSurface(cell, pid, curNormal, hitPos, tCurr, op);
            if (op >= 0.99) {{
              accumCol += (1.0 - accumAlpha) * shaded;
              accumAlpha = 1.0;
              break;
            }} else {{
              accumCol += (1.0 - accumAlpha) * op * shaded;
              accumAlpha += (1.0 - accumAlpha) * op;
              if (accumAlpha >= 0.96) {{
                accumAlpha = 1.0;
                break;
              }}
            }}
          }}
        }}
        prevPid = pid;

        if (tMax.x <= tMax.y && tMax.x <= tMax.z) {{
          tCurr = tMax.x;
          tMax.x += tDelta.x;
          cell.x += stepDir.x;
          curNormal = ivec3(-stepDir.x, 0, 0);
        }} else if (tMax.y <= tMax.z) {{
          tCurr = tMax.y;
          tMax.y += tDelta.y;
          cell.y += stepDir.y;
          curNormal = ivec3(0, -stepDir.y, 0);
        }} else {{
          tCurr = tMax.z;
          tMax.z += tDelta.z;
          cell.z += stepDir.z;
          curNormal = ivec3(0, 0, -stepDir.z);
        }}

        if (any(lessThan(cell, uClipMin)) || any(greaterThanEqual(cell, uClipMax))) {{
          break;
        }}
      }}
    }}

    if (accumAlpha < 0.99) {{
      if (!frontBoxComposited && aBoxFront > 0.01) {{
        float a = aBoxFront * 0.85;
        accumCol += (1.0 - accumAlpha) * a * uBoxLineColor;
        accumAlpha += (1.0 - accumAlpha) * a;
      }}
      if (!sliceComposited && sliceAlpha > 0.001) {{
        accumCol += (1.0 - accumAlpha) * sliceAlpha * sliceColor;
        accumAlpha += (1.0 - accumAlpha) * sliceAlpha;
      }}
      if (aBoxBack > 0.01) {{
        float a = aBoxBack * 0.45;
        accumCol += (1.0 - accumAlpha) * a * uBoxLineColor;
        accumAlpha += (1.0 - accumAlpha) * a;
      }}
    }}

    vec3 finalCol = accumCol + (1.0 - accumAlpha) * uBgColor;
    outColor = vec4(finalCol, 1.0);
  }}`;

  function compileShader(type, src) {{
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {{
      const log = gl.getShaderInfoLog(sh) || "Shader compile failed";
      gl.deleteShader(sh);
      throw new Error(log);
    }}
    return sh;
  }}

  let prog;
  try {{
    const vs = compileShader(gl.VERTEX_SHADER, VS_SRC);
    const fs = compileShader(gl.FRAGMENT_SHADER, FS_SRC);
    prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {{
      throw new Error(gl.getProgramInfoLog(prog) || "Program link failed");
    }}
  }} catch (err) {{
    showError("WebGL2 Shader Error: " + err.message);
    return;
  }}

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
  const aPosLoc = gl.getAttribLocation(prog, "aPos");
  gl.enableVertexAttribArray(aPosLoc);
  gl.vertexAttribPointer(aPosLoc, 2, gl.FLOAT, false, 0, 0);

  const U = {{
    uGrid: gl.getUniformLocation(prog, "uGrid"),
    uDims: gl.getUniformLocation(prog, "uDims"),
    uClipMin: gl.getUniformLocation(prog, "uClipMin"),
    uClipMax: gl.getUniformLocation(prog, "uClipMax"),
    uResolution: gl.getUniformLocation(prog, "uResolution"),
    uCamPos: gl.getUniformLocation(prog, "uCamPos"),
    uCamRight: gl.getUniformLocation(prog, "uCamRight"),
    uCamUp: gl.getUniformLocation(prog, "uCamUp"),
    uCamFwd: gl.getUniformLocation(prog, "uCamFwd"),
    uTanHalfFov: gl.getUniformLocation(prog, "uTanHalfFov"),
    uBgColor: gl.getUniformLocation(prog, "uBgColor"),
    uBoxLineColor: gl.getUniformLocation(prog, "uBoxLineColor"),
    uPhaseColor: gl.getUniformLocation(prog, "uPhaseColor"),
    uPhaseOpacity: gl.getUniformLocation(prog, "uPhaseOpacity"),
    uEdgeMode: gl.getUniformLocation(prog, "uEdgeMode"),
    uEdgeTone: gl.getUniformLocation(prog, "uEdgeTone"),
    uEnableAO: gl.getUniformLocation(prog, "uEnableAO"),
    uShowBox: gl.getUniformLocation(prog, "uShowBox"),
    uSliceAxis: gl.getUniformLocation(prog, "uSliceAxis"),
    uSlicePos: gl.getUniformLocation(prog, "uSlicePos"),
    uMaxSteps: gl.getUniformLocation(prog, "uMaxSteps"),
  }};

  const [NX, NY, NZ] = CFG.dims;
  const diag = Math.hypot(NX, NY, NZ);
  const state = {{
    theta: -Math.PI * 0.25,
    phi: 0.56,
    dist: diag * 1.48,
    target: [NX * 0.5, NY * 0.5, NZ * 0.5],
    edgeMode: CFG.edgeMode,
    edgeTone: CFG.edgeTone,
    enableAO: CFG.enableAO ? 1 : 0,
    showBox: CFG.showBox ? 1 : 0,
    clipMin: CFG.clipMin.slice(),
    clipMax: CFG.clipMax.slice(),
    opacities: new Float32Array(CFG.opacities),
    darkBg: detectInitialDarkTheme(),
    dragging: false,
    ready: false,
  }};

  document.body.classList.toggle("dark", state.darkBg);

  const flatColors = new Float32Array(16 * 3);
  for (let i = 0; i < 16; i++) {{
    flatColors[i * 3 + 0] = CFG.colors[i][0];
    flatColors[i * 3 + 1] = CFG.colors[i][1];
    flatColors[i * 3 + 2] = CFG.colors[i][2];
  }}

  let rafPending = false;
  let idleTimer = null;
  let lastFrameMs = 0;
  let gizmoHitTargets = [];
  const gridTex = gl.createTexture();

  function setCameraPreset(name, triggerRender) {{
    state.target = [NX * 0.5, NY * 0.5, NZ * 0.5];
    state.dist = diag * 1.48;
    if (name === "top" || name === "+Z") {{
      state.theta = -Math.PI * 0.5;
      state.phi = Math.PI * 0.495;
    }} else if (name === "-Z") {{
      state.theta = -Math.PI * 0.5;
      state.phi = -Math.PI * 0.495;
    }} else if (name === "front" || name === "-Y") {{
      state.theta = -Math.PI * 0.5;
      state.phi = 0.0;
    }} else if (name === "+Y") {{
      state.theta = Math.PI * 0.5;
      state.phi = 0.0;
    }} else if (name === "side" || name === "+X") {{
      state.theta = 0.0;
      state.phi = 0.0;
    }} else if (name === "-X") {{
      state.theta = Math.PI;
      state.phi = 0.0;
    }} else {{
      state.theta = -Math.PI * 0.25;
      state.phi = 0.56;
    }}
    if (triggerRender !== false) {{
      if (typeof saveViewState === "function") saveViewState();
      requestRender();
    }}
  }}

  function drawGizmo(rx, ry, rz, upx, upy, upz, fx, fy, fz) {{
    if (!gizmoCanvas || !gizmoCtx) return;
    const cssSize = 90;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pxSize = Math.round(cssSize * dpr);
    if (gizmoCanvas.width !== pxSize || gizmoCanvas.height !== pxSize) {{
      gizmoCanvas.width = pxSize;
      gizmoCanvas.height = pxSize;
    }}
    const ctx = gizmoCtx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssSize, cssSize);

    const cx = cssSize * 0.5;
    const cy = cssSize * 0.5;
    const armLen = 28;

    // Subtle translucent compass backdrop
    ctx.beginPath();
    ctx.arc(cx, cy, 41, 0, Math.PI * 2);
    ctx.fillStyle = state.darkBg ? "rgba(15, 23, 42, 0.58)" : "rgba(255, 255, 255, 0.72)";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = state.darkBg ? "rgba(148, 163, 184, 0.35)" : "rgba(100, 116, 139, 0.32)";
    ctx.stroke();

    const axes = [
      {{ label: "X", snap: "+X", vec: [1, 0, 0], color: "#ef4444", pos: true }},
      {{ label: "Y", snap: "+Y", vec: [0, 1, 0], color: "#22c55e", pos: true }},
      {{ label: "Z", snap: "+Z", vec: [0, 0, 1], color: "#3b82f6", pos: true }},
      {{ label: "",  snap: "-X", vec: [-1, 0, 0], color: "#ef4444", pos: false }},
      {{ label: "",  snap: "-Y", vec: [0, -1, 0], color: "#22c55e", pos: false }},
      {{ label: "",  snap: "-Z", vec: [0, 0, -1], color: "#3b82f6", pos: false }},
    ];

    const projected = axes.map((a) => {{
      const [vx, vy, vz] = a.vec;
      const sx = vx * rx + vy * ry + vz * rz;
      const sy = vx * upx + vy * upy + vz * upz;
      const depth = vx * fx + vy * fy + vz * fz; // larger = farther from camera
      return {{
        ...a,
        px: cx + sx * armLen,
        py: cy - sy * armLen,
        depth,
      }};
    }});

    // Draw back-to-front (largest depth first)
    projected.sort((a, b) => b.depth - a.depth);
    gizmoHitTargets = [];

    for (const item of projected) {{
      if (item.pos) {{
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(item.px, item.py);
        ctx.strokeStyle = item.color;
        ctx.lineWidth = item.depth < 0.2 ? 2.4 : 1.7;
        ctx.lineCap = "round";
        ctx.stroke();

        const r = 8.5;
        ctx.beginPath();
        ctx.arc(item.px, item.py, r, 0, Math.PI * 2);
        ctx.fillStyle = item.color;
        ctx.fill();
        ctx.font = "bold 10px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#ffffff";
        ctx.fillText(item.label, item.px, item.py + 0.5);
        gizmoHitTargets.push({{ x: item.px, y: item.py, r: r + 3, snap: item.snap }});
      }} else {{
        const r = 4.5;
        ctx.beginPath();
        ctx.arc(item.px, item.py, r, 0, Math.PI * 2);
        ctx.fillStyle = state.darkBg ? "rgba(30, 41, 59, 0.85)" : "rgba(241, 245, 249, 0.90)";
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = item.color;
        ctx.stroke();
        gizmoHitTargets.push({{ x: item.px, y: item.py, r: r + 4, snap: item.snap }});
      }}
    }}

    // Origin dot
    ctx.beginPath();
    ctx.arc(cx, cy, 2.5, 0, Math.PI * 2);
    ctx.fillStyle = state.darkBg ? "#cbd5e1" : "#475569";
    ctx.fill();
    ctx.restore();
  }}

  if (gizmoCanvas) {{
    gizmoCanvas.addEventListener("click", (e) => {{
      const rect = gizmoCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      // Check front-most targets first (reverse of draw order)
      for (let i = gizmoHitTargets.length - 1; i >= 0; i--) {{
        const t = gizmoHitTargets[i];
        if (Math.hypot(mx - t.x, my - t.y) <= t.r) {{
          setCameraPreset(t.snap);
          return;
        }}
      }}
      setCameraPreset("iso");
    }});
  }}

  function resizeCanvas(lowRes) {{
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, lowRes ? 0.85 : 1.5);
    const w = Math.max(64, Math.round(rect.width * dpr));
    const h = Math.max(64, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {{
      canvas.width = w;
      canvas.height = h;
    }}
  }}

  function renderNow(lowRes) {{
    if (!state.ready) return;
    const t0 = performance.now();
    resizeCanvas(lowRes);
    gl.viewport(0, 0, canvas.width, canvas.height);

    const cp = Math.cos(state.phi), sp = Math.sin(state.phi);
    const ct = Math.cos(state.theta), st = Math.sin(state.theta);
    const camPos = [
      state.target[0] + state.dist * cp * ct,
      state.target[1] + state.dist * cp * st,
      state.target[2] + state.dist * sp,
    ];
    let fx = state.target[0] - camPos[0];
    let fy = state.target[1] - camPos[1];
    let fz = state.target[2] - camPos[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;

    let ux = 0, uy = 0, uz = 1;
    if (Math.abs(fz) > 0.995) {{ ux = 0; uy = 1; uz = 0; }}
    let rx = fy * uz - fz * uy;
    let ry = fz * ux - fx * uz;
    let rz = fx * uy - fy * ux;
    const rl = Math.hypot(rx, ry, rz) || 1;
    rx /= rl; ry /= rl; rz /= rl;
    const upx = ry * fz - rz * fy;
    const upy = rz * fx - rx * fz;
    const upz = rx * fy - ry * fx;

    gl.useProgram(prog);
    gl.bindVertexArray(vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, gridTex);

    gl.uniform1i(U.uGrid, 0);
    gl.uniform3i(U.uDims, NX, NY, NZ);
    gl.uniform3i(U.uClipMin, state.clipMin[0], state.clipMin[1], state.clipMin[2]);
    gl.uniform3i(U.uClipMax, state.clipMax[0], state.clipMax[1], state.clipMax[2]);
    gl.uniform2f(U.uResolution, canvas.width, canvas.height);
    gl.uniform3f(U.uCamPos, camPos[0], camPos[1], camPos[2]);
    gl.uniform3f(U.uCamRight, rx, ry, rz);
    gl.uniform3f(U.uCamUp, upx, upy, upz);
    gl.uniform3f(U.uCamFwd, fx, fy, fz);
    gl.uniform1f(U.uTanHalfFov, Math.tan(34.0 * Math.PI / 360.0));
    if (state.darkBg) {{
      gl.clearColor(0.055, 0.067, 0.090, 1.0);
      gl.uniform3f(U.uBgColor, 0.055, 0.067, 0.090);
      gl.uniform3f(U.uBoxLineColor, 0.58, 0.67, 0.78);
    }} else {{
      gl.clearColor(0.968, 0.976, 0.986, 1.0);
      gl.uniform3f(U.uBgColor, 0.968, 0.976, 0.986);
      gl.uniform3f(U.uBoxLineColor, 0.48, 0.56, 0.66);
    }}
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform3fv(U.uPhaseColor, flatColors);
    gl.uniform1fv(U.uPhaseOpacity, state.opacities);
    gl.uniform1i(U.uEdgeMode, state.edgeMode);
    gl.uniform1i(U.uEdgeTone, state.edgeTone);
    gl.uniform1i(U.uEnableAO, state.enableAO);
    gl.uniform1i(U.uShowBox, state.showBox);
    gl.uniform1i(U.uSliceAxis, CFG.sliceAxis);
    gl.uniform1f(U.uSlicePos, CFG.slicePos);
    gl.uniform1i(U.uMaxSteps, (NX + NY + NZ) + 12);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    const glErr = gl.getError();
    if (glErr !== gl.NO_ERROR) {{
      showError("WebGL2 Draw Error code: 0x" + glErr.toString(16));
      return;
    }}
    drawGizmo(rx, ry, rz, upx, upy, upz, fx, fy, fz);
    lastFrameMs = performance.now() - t0;
    hudStatus.textContent =
      `WebGL2 DDA 1:1 | ${{NX}}×${{NY}}×${{NZ}} | ${{canvas.width}}×${{canvas.height}}px | ${{lastFrameMs.toFixed(1)}} ms`;
  }}

  function requestRender() {{
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => {{
      rafPending = false;
      renderNow(state.dragging);
      if (state.dragging) {{
        clearTimeout(idleTimer);
        idleTimer = setTimeout(() => {{
          if (!state.dragging) renderNow(false);
        }}, 120);
      }}
    }});
  }}

  // Drawer open/close helpers
  function setDrawerOpen(open) {{
    drawer.classList.toggle("open", open);
    document.getElementById("btnPanel").classList.toggle("active", open);
  }}

  document.getElementById("btnPanel").addEventListener("click", () => {{
    setDrawerOpen(!drawer.classList.contains("open"));
  }});
  document.getElementById("btnCloseDrawer").addEventListener("click", () => setDrawerOpen(false));
  document.getElementById("btnDoneDrawer").addEventListener("click", () => setDrawerOpen(false));
  window.addEventListener("keydown", (e) => {{
    if (e.key === "Escape" && drawer.classList.contains("open")) {{
      setDrawerOpen(false);
    }}
  }});

  // Mouse & touch controls (quick click on canvas closes open drawer; drag keeps it open)
  let dragMode = null;
  let lastX = 0, lastY = 0;
  let downX = 0, downY = 0;
  let movedDist = 0;

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {{
    canvas.setPointerCapture(e.pointerId);
    state.dragging = true;
    dragMode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    lastX = downX = e.clientX;
    lastY = downY = e.clientY;
    movedDist = 0;
  }});
  canvas.addEventListener("pointermove", (e) => {{
    if (!state.dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    movedDist += Math.hypot(dx, dy);
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "orbit") {{
      state.theta -= dx * 0.0085;
      state.phi = Math.max(-Math.PI * 0.495, Math.min(Math.PI * 0.495, state.phi + dy * 0.0085));
    }} else {{
      const panScale = state.dist * 0.0014;
      const cp = Math.cos(state.phi), sp = Math.sin(state.phi);
      const ct = Math.cos(state.theta), st = Math.sin(state.theta);
      const rx = -st, ry = ct, rz = 0;
      const ux = -sp * ct, uy = -sp * st, uz = cp;
      state.target[0] += (-dx * rx + dy * ux) * panScale;
      state.target[1] += (-dx * ry + dy * uy) * panScale;
      state.target[2] += (-dx * rz + dy * uz) * panScale;
    }}
    requestRender();
  }});
  function endDrag() {{
    if (!state.dragging) return;
    const wasClick = movedDist < 4;
    state.dragging = false;
    dragMode = null;
    if (wasClick && drawer.classList.contains("open")) {{
      setDrawerOpen(false);
    }}
    saveViewState();
    requestAnimationFrame(() => renderNow(false));
  }}
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (e) => {{
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0012);
    state.dist = Math.max(diag * 0.15, Math.min(diag * 4.5, state.dist * factor));
    saveViewState();
    requestRender();
  }}, {{ passive: false }});
  canvas.addEventListener("dblclick", () => setCameraPreset("iso"));
  window.addEventListener("resize", () => requestRender());

  // Toolbar bindings
  function syncToolbarActive() {{
    document.querySelectorAll("[data-edge]").forEach(b => {{
      b.classList.toggle("active", Number(b.dataset.edge) === state.edgeMode);
    }});
    document.querySelectorAll("[data-tone]").forEach(b => {{
      b.classList.toggle("active", Number(b.dataset.tone) === state.edgeTone);
    }});
    document.getElementById("btnAO").classList.toggle("active", state.enableAO === 1);
    document.getElementById("btnBox").classList.toggle("active", state.showBox === 1);
    const bgBtn = document.getElementById("btnThemeInline");
    if (bgBtn) {{
      bgBtn.textContent = state.darkBg ? "Dark" : "Light";
    }}
  }}

  document.querySelectorAll("[data-cam]").forEach(btn => {{
    btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
  }});
  document.querySelectorAll("[data-edge]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.edgeMode = Number(btn.dataset.edge);
      syncToolbarActive();
      requestRender();
    }});
  }});
  document.querySelectorAll("[data-tone]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.edgeTone = Number(btn.dataset.tone);
      syncToolbarActive();
      requestRender();
    }});
  }});
  document.getElementById("btnAO").addEventListener("click", () => {{
    state.enableAO = state.enableAO ? 0 : 1;
    syncToolbarActive();
    requestRender();
  }});
  document.getElementById("btnBox").addEventListener("click", () => {{
    state.showBox = state.showBox ? 0 : 1;
    syncToolbarActive();
    requestRender();
  }});

  function toggleTheme() {{
    state.darkBg = !state.darkBg;
    document.body.classList.toggle("dark", state.darkBg);
    syncToolbarActive();
    saveViewState();
    requestRender();
  }}
  function savePng() {{
    renderNow(false);
    const a = document.createElement("a");
    a.download = "microsimflow_voxel_3d.png";
    a.href = canvas.toDataURL("image/png");
    a.click();
  }}
  const btnTheme = document.getElementById("btnTheme");
  const btnSnap = document.getElementById("btnSnap");
  if (btnTheme) btnTheme.addEventListener("click", toggleTheme);
  if (btnSnap) btnSnap.addEventListener("click", savePng);
  document.getElementById("btnThemeInline").addEventListener("click", toggleTheme);
  document.getElementById("btnSnapInline").addEventListener("click", savePng);

  // Build interactive phase controls inside drawer
  const phaseContainer = document.getElementById("phaseControls");
  CFG.phases.forEach(p => {{
    const row = document.createElement("div");
    row.className = "phase-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = p.visible;
    const sw = document.createElement("span");
    sw.className = "swatch";
    sw.style.background = p.color;
    const txt = document.createElement("span");
    txt.textContent = p.label;
    const lbl = document.createElement("label");
    lbl.appendChild(cb);
    lbl.appendChild(sw);
    lbl.appendChild(txt);
    const rng = document.createElement("input");
    rng.type = "range";
    rng.min = "0.05";
    rng.max = "1.0";
    rng.step = "0.05";
    rng.value = String(p.opacity);

    function updatePhase() {{
      state.opacities[p.id] = cb.checked ? Number(rng.value) : 0.0;
      requestRender();
    }}
    cb.addEventListener("change", updatePhase);
    rng.addEventListener("input", () => {{
      cb.checked = true;
      updatePhase();
    }});

    row.appendChild(lbl);
    row.appendChild(rng);
    phaseContainer.appendChild(row);
  }});

  // Clip sliders
  const clipEls = [
    ["clipX", "clipXVal", 0, NX],
    ["clipY", "clipYVal", 1, NY],
    ["clipZ", "clipZVal", 2, NZ],
  ];
  function syncClipUI() {{
    clipEls.forEach(([id, valId, ax, maxD]) => {{
      const el = document.getElementById(id);
      const valEl = document.getElementById(valId);
      el.min = String(state.clipMin[ax] + 1);
      el.max = String(maxD);
      el.value = String(state.clipMax[ax]);
      valEl.textContent = String(state.clipMax[ax]);
    }});
  }}
  clipEls.forEach(([id, valId, ax]) => {{
    const el = document.getElementById(id);
    const valEl = document.getElementById(valId);
    el.addEventListener("input", () => {{
      state.clipMax[ax] = Number(el.value);
      valEl.textContent = el.value;
      requestRender();
    }});
  }});
  document.getElementById("btnResetClip").addEventListener("click", () => {{
    state.clipMin = [0, 0, 0];
    state.clipMax = [NX, NY, NZ];
    syncClipUI();
    requestRender();
  }});
  syncClipUI();
  syncToolbarActive();

  // Persist & restore camera orbit/pan/zoom across iframe remounts (e.g., 2D slice sync)
  const STORAGE_ID = CFG.storageKey ? ("microsimflow_w2_" + CFG.storageKey) : "";
  function saveViewState() {{
    if (!STORAGE_ID) return;
    try {{
      window.sessionStorage.setItem(STORAGE_ID, JSON.stringify({{
        theta: state.theta,
        phi: state.phi,
        dist: state.dist,
        target: state.target,
        darkBg: state.darkBg,
        cameraPreset: CFG.cameraPreset,
      }}));
    }} catch (_e) {{}}
  }}
  function tryRestoreViewState() {{
    if (!STORAGE_ID) return false;
    try {{
      const raw = window.sessionStorage.getItem(STORAGE_ID);
      if (!raw) return false;
      const saved = JSON.parse(raw);
      if (!saved || saved.cameraPreset !== CFG.cameraPreset) return false;
      if (typeof saved.theta === "number" && Number.isFinite(saved.theta)) state.theta = saved.theta;
      if (typeof saved.phi === "number" && Number.isFinite(saved.phi)) state.phi = saved.phi;
      if (typeof saved.dist === "number" && Number.isFinite(saved.dist)) state.dist = saved.dist;
      if (Array.isArray(saved.target) && saved.target.length === 3) {{
        state.target = saved.target.map(Number);
      }}
      if (typeof saved.darkBg === "boolean") {{
        state.darkBg = saved.darkBg;
        document.body.classList.toggle("dark", state.darkBg);
      }}
      return true;
    }} catch (_e) {{
      return false;
    }}
  }}

  // Initialize camera preset safely after all declarations (restoring saved camera if same preset)
  setCameraPreset(CFG.cameraPreset, false);
  if (tryRestoreViewState()) {{
    syncToolbarActive();
  }}

  if (typeof ResizeObserver === "function") {{
    const ro = new ResizeObserver(() => requestRender());
    ro.observe(canvas.parentElement || canvas);
  }}

  async function loadVoxelTexture() {{
    if (typeof DecompressionStream !== "function") {{
      throw new Error("Browser lacks native DecompressionStream('gzip'). Please use a modern Chrome/Edge/Firefox/Safari.");
    }}
    const binStr = atob(GRID_GZ_B64);
    const gzBytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) gzBytes[i] = binStr.charCodeAt(i);

    const ds = new DecompressionStream("gzip");
    const stream = new Blob([gzBytes]).stream().pipeThrough(ds);
    const buf = await new Response(stream).arrayBuffer();
    const voxels = new Uint8Array(buf);
    const expected = NX * NY * NZ;
    if (voxels.length !== expected) {{
      throw new Error(`Decompressed voxel count mismatch: got ${{voxels.length}}, expected ${{expected}}.`);
    }}

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_3D, gridTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    gl.texImage3D(
      gl.TEXTURE_3D,
      0,
      gl.R8UI,
      NX,
      NY,
      NZ,
      0,
      gl.RED_INTEGER,
      gl.UNSIGNED_BYTE,
      voxels
    );
    const texErr = gl.getError();
    if (texErr !== gl.NO_ERROR) {{
      throw new Error("WebGL2 texImage3D failed with error code 0x" + texErr.toString(16));
    }}
    state.ready = true;
    renderNow(false);
  }}

  loadVoxelTexture().catch(err => showError("Failed to initialize 3D voxel texture: " + err.message));
  }} catch (err) {{
    showError("Initialization Error: " + (err && err.message ? err.message : String(err)));
  }}
}})();
</script>
</body>
</html>
"""
