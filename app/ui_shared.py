from __future__ import annotations

import copy
import datetime
import html as html_lib
import io
import json
import os
import re
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageColor
from skimage.measure import marching_cubes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATUS_EVICTED = "Evicted"
STATUS_PENDING = "Pending"
STATUS_RUNNING = "Running"
STATUS_COMPLETED = "Completed"
STATUS_ERROR = "Error"
STATUS_INTERRUPTED = "Interrupted"
CACHE_DIR_NAME = ".gui_preview_cache"
PREVIEW_CACHE_MAX_BYTES = 512 * 1024 * 1024
PREVIEW_CACHE_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
DOWNLOAD_DIR_NAME = ".gui_downloads"
QUEUE_STATE_FILENAME = ".builder_queue_state.json"

BASE_PHASE_COLORS: dict[int, str] = {
    0: "#334155",  # Polymer A (Matrix)
    1: "#3b82f6",  # Polymer B
    2: "#14b8a6",  # Secondary Interface (Tunneling / Kapitza)
    3: "#84cc16",  # Primary Interface (Direct Contact)
}

FILLER_PHASE_COLORS: list[str] = [
    "#f97316",  # Filler 1 (ID 4)
    "#eab308",  # Filler 2 (ID 5)
    "#ec4899",  # Filler 3 (ID 6)
    "#a855f7",  # Filler 4 (ID 7)
    "#06b6d4",  # Filler 5 (ID 8)
    "#ef4444",  # Filler 6 (ID 9)
]

CAMERA_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    "Isometric (Z up)": {
        "eye": {"x": 1.55, "y": -1.55, "z": 1.25},
        "up": {"x": 0.0, "y": 0.0, "z": 1.0},
    },
    "Top (XY)": {
        "eye": {"x": 0.0, "y": -0.01, "z": 2.35},
        "up": {"x": 0.0, "y": 1.0, "z": 0.0},
    },
    "Front (XZ)": {
        "eye": {"x": 0.0, "y": -2.35, "z": 0.0},
        "up": {"x": 0.0, "y": 0.0, "z": 1.0},
    },
    "Side (YZ)": {
        "eye": {"x": 2.35, "y": 0.0, "z": 0.0},
        "up": {"x": 0.0, "y": 0.0, "z": 1.0},
    },
}

SURFACE_STYLE_SMOOTH = "Smooth (Isosurface)"
SURFACE_STYLE_VOXEL = "Voxel (Box)"
SURFACE_STYLE_WEBGL2 = "Voxel (WebGL2 1:1)"
SURFACE_STYLES = [
    SURFACE_STYLE_WEBGL2,
    SURFACE_STYLE_VOXEL,
    SURFACE_STYLE_SMOOTH,
]

VOXEL_EDGE_CREASE = "Crease (90°)"
VOXEL_EDGE_ALL = "All voxels"
VOXEL_EDGE_OFF = "Off"
VOXEL_EDGE_MODES = [VOXEL_EDGE_CREASE, VOXEL_EDGE_ALL, VOXEL_EDGE_OFF]

VOXEL_EDGE_TONE_SOFT = "Soft (Bright)"
VOXEL_EDGE_TONE_HIGHLIGHT = "Highlight (Light)"
VOXEL_EDGE_TONE_DARK = "Crisp (Dark)"
VOXEL_EDGE_TONES = [
    VOXEL_EDGE_TONE_SOFT,
    VOXEL_EDGE_TONE_HIGHLIGHT,
    VOXEL_EDGE_TONE_DARK,
]

# (rgb_scale, white_lift, crease_width, all_width)
VOXEL_EDGE_TONE_SPECS: dict[str, tuple[float, float, float, float]] = {
    VOXEL_EDGE_TONE_SOFT: (0.76, 0.12, 1.2, 0.95),
    VOXEL_EDGE_TONE_HIGHLIGHT: (1.00, 0.54, 1.25, 1.0),
    VOXEL_EDGE_TONE_DARK: (0.45, 0.00, 1.6, 1.2),
}

# Per-direction shading for bright stacked-block appearance:
# index order matches extract_voxel_box_mesh: 0:+Z, 1:-Z, 2:+Y, 3:-Y, 4:+X, 5:-X
VOXEL_DIR_SHADE_PARAMS: tuple[tuple[float, float], ...] = (
    (1.00, 0.28),  # 0: +Z (top face - brightest sunlit block top)
    (0.78, 0.00),  # 1: -Z (bottom face - soft underside)
    (0.89, 0.03),  # 2: +Y (back side)
    (1.00, 0.09),  # 3: -Y (front-facing side)
    (0.96, 0.03),  # 4: +X (right-facing side)
    (0.84, 0.01),  # 5: -X (left-facing side)
)


def shade_hex_color(hex_color: str, factor: float = 1.0, lift: float = 0.0) -> str:
    """Scale a #RRGGBB color and optionally lift it toward white (0..1)."""
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16) * factor
    g = int(h[2:4], 16) * factor
    b = int(h[4:6], 16) * factor
    if lift > 0.0:
        r = r + (255.0 - r) * lift
        g = g + (255.0 - g) * lift
        b = b + (255.0 - b) * lift
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def get_voxel_face_palette(phase_id: int) -> tuple[str, ...]:
    """Return 6 directional hex colors (+Z, -Z, +Y, -Y, +X, -X) for a phase."""
    base = get_phase_color(phase_id)
    return tuple(shade_hex_color(base, fac, lift) for fac, lift in VOXEL_DIR_SHADE_PARAMS)


def get_voxel_edge_color(
    phase_id: int,
    edge_tone: str = VOXEL_EDGE_TONE_SOFT,
) -> str:
    """Return a phase-matched voxel edge color tuned by tone preset."""
    factor, lift, _, _ = VOXEL_EDGE_TONE_SPECS.get(
        edge_tone, VOXEL_EDGE_TONE_SPECS[VOXEL_EDGE_TONE_SOFT]
    )
    return shade_hex_color(get_phase_color(phase_id), factor, lift)


def get_voxel_edge_width(
    edge_mode: str,
    edge_tone: str = VOXEL_EDGE_TONE_SOFT,
) -> float:
    """Return appropriate screen-space line width for the chosen edge mode and tone."""
    _, _, crease_w, all_w = VOXEL_EDGE_TONE_SPECS.get(
        edge_tone, VOXEL_EDGE_TONE_SPECS[VOXEL_EDGE_TONE_SOFT]
    )
    return crease_w if edge_mode == VOXEL_EDGE_CREASE else all_w


def get_phase_color(phase_id: int) -> str:
    pid = int(phase_id)
    if pid in BASE_PHASE_COLORS:
        return BASE_PHASE_COLORS[pid]
    return FILLER_PHASE_COLORS[(pid - 4) % len(FILLER_PHASE_COLORS)]


def get_phase_label(phase_id: int) -> str:
    pid = int(phase_id)
    if pid == 0:
        return "Polymer A (ID 0)"
    if pid == 1:
        return "Polymer B (ID 1)"
    if pid == 2:
        return "Secondary Inter (ID 2)"
    if pid == 3:
        return "Primary Inter (ID 3)"
    return f"Filler {pid - 3} (ID {pid})"


def resolve_project_path(path_like: str | os.PathLike[str]) -> Path:
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def ensure_project_dir(path_like: str | os.PathLike[str]) -> Path:
    path = resolve_project_path(path_like)
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_bytes(size_bytes: int) -> str:
    value = float(max(0, size_bytes))
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def display_project_path(path_like: str | os.PathLike[str]) -> str:
    path = resolve_project_path(path_like)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def write_directory_zip_file(
    path_like: str | os.PathLike[str],
    output_filename: str,
) -> Path:
    directory = ensure_project_dir(path_like)
    download_dir = ensure_project_dir(DOWNLOAD_DIR_NAME)
    zip_path = download_dir / output_filename
    temp_path = zip_path.with_suffix(".tmp")
    with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{directory.name}/", b"")
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            arcname = Path(directory.name) / path.relative_to(directory)
            zf.write(path, arcname.as_posix())
    temp_path.replace(zip_path)
    return zip_path


def build_model_bundle_zip_bytes(
    step_stem_path: str | os.PathLike[str],
    base_stem_path: str | os.PathLike[str] | None = None,
) -> tuple[bytes, list[str]]:
    """Bundle all generated artifacts for a single model step into an in-memory ZIP."""
    step_stem = resolve_project_path(step_stem_path)
    parent_dir = step_stem.parent
    stem_name = step_stem.name

    candidate_paths: list[Path] = []
    if parent_dir.exists():
        for suffix in (
            ".phases.raw",
            ".raw",
            ".nf",
            ".vti",
            ".pv",
            ".arrow",
            "_slice.png",
            "_metrics.txt",
            "_gui.json",
        ):
            p = parent_dir / f"{stem_name}{suffix}"
            if p.exists() and p.is_file():
                candidate_paths.append(p)

        vtm_path = parent_dir / "vtm" / f"{stem_name}.vtm"
        if vtm_path.exists() and vtm_path.is_file():
            candidate_paths.append(vtm_path)

    if base_stem_path is not None:
        base_stem = resolve_project_path(base_stem_path)
        for p in (
            base_stem.parent / f"{base_stem.name}_build.log",
            base_stem.parent / "vtm" / f"{base_stem.name}.pvd",
        ):
            if p.exists() and p.is_file() and p not in candidate_paths:
                candidate_paths.append(p)

    buf = io.BytesIO()
    included: list[str] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in candidate_paths:
            try:
                arcname = file_path.relative_to(parent_dir).as_posix()
            except ValueError:
                arcname = file_path.name
            zf.write(file_path, arcname)
            included.append(arcname)
    return buf.getvalue(), included


def result_index(df: pd.DataFrame) -> dict[Path, dict]:
    """Resolve project-relative and absolute names to the same model."""
    if "Basename" not in df:
        return {}
    return {
        resolve_project_path(str(row["Basename"])).resolve(): row
        for row in df.to_dict("records") if pd.notna(row["Basename"])
    }


def slice_png(grid: np.ndarray, axis: str, index: int) -> bytes:
    """Use the same phase palette and upward Y axis as the Plotly heatmap."""
    plane = np.take(grid, index, axis="ZYX".index(axis))
    palette = np.array([ImageColor.getrgb(get_phase_color(i)) for i in range(256)], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(palette[plane[::-1]]).save(buf, format="PNG")
    return buf.getvalue()


def scan_cached_raw_models(
    search_dir: str | os.PathLike[str] = CACHE_DIR_NAME,
    csv_log_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Scan a directory for generated .raw models so crashed/reloaded sessions can recover them."""
    root = resolve_project_path(search_dir)
    if not root.exists() or not root.is_dir():
        return pd.DataFrame()

    csv_lookup_by_stem = {}
    if csv_log_path:
        csv_file = resolve_project_path(csv_log_path)
        if csv_file.is_file():
            try:
                csv_lookup_by_stem = result_index(load_csv_log(str(csv_file), get_file_mtime_ns(csv_file)))
            except (OSError, ValueError):
                pass

    records: list[dict[str, object]] = []
    for raw_path in sorted(
        root.rglob("*.raw"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
        reverse=True,
    ):
        if not raw_path.is_file() or raw_path.name.endswith(".phases.raw"):
            continue
        stem_path = raw_path.with_suffix("")
        stem_name = stem_path.name
        nf_path = raw_path.with_suffix(".nf")
        if not nf_path.exists() and stem_name.endswith("_final"):
            alt_nf = raw_path.parent / f"{stem_name[:-6]}_meta.nf"
            if alt_nf.exists():
                nf_path = alt_nf

        gui_meta_path = raw_path.parent / f"{stem_name}_gui.json"
        gui_meta: dict[str, object] = {}
        if gui_meta_path.exists():
            try:
                gui_meta = json.loads(gui_meta_path.read_text(encoding="utf-8"))
            except Exception:
                gui_meta = {}

        csv_meta = csv_lookup_by_stem.get(stem_path.resolve(), {})

        stat = raw_path.stat()
        nz, ny, nx = (0, 0, 0)
        if nf_path.exists():
            nz, ny, nx = read_grid_shape(str(nf_path), 0)
        if nz == 0 and isinstance(csv_meta.get("Grid_Size"), str):
            parts = str(csv_meta["Grid_Size"]).split("x")
            if len(parts) == 3:
                try:
                    nx, ny, nz = int(parts[0]), int(parts[1]), int(parts[2])
                except ValueError:
                    nz, ny, nx = (0, 0, 0)
        if nz == 0:
            side = int(round(stat.st_size ** (1.0 / 3.0)))
            if side > 0 and side ** 3 == stat.st_size:
                nz = ny = nx = side

        grid_label = f"{nx}x{ny}x{nz}" if (nz > 0 and ny > 0 and nx > 0) else "Unknown"
        recipe = str(gui_meta.get("recipe") or csv_meta.get("Recipe") or "")
        bg_type = str(gui_meta.get("bg_type") or csv_meta.get("BG_Type") or "")
        mode = str(gui_meta.get("physics_mode") or csv_meta.get("Mode") or "")
        stretch_val = gui_meta.get("stretch")
        if stretch_val is None and pd.notna(csv_meta.get("Stretch_Ratio")):
            stretch_val = csv_meta.get("Stretch_Ratio")
        if stretch_val is None:
            m_stretch = re.search(r"_L([0-9]+\.[0-9]+)$", stem_name)
            if m_stretch:
                stretch_val = float(m_stretch.group(1))
        seed_val = gui_meta.get("seed", csv_meta.get("Seed"))
        if pd.isna(seed_val):
            match = re.search(r"_seed(\d+)(?:_|$)", stem_name)
            seed_val = int(match[1]) if match else -1
        out_base = str(gui_meta.get("out_base") or re.sub(r"_L[0-9]+\.[0-9]+$", "", str(stem_path)))

        records.append(
            {
                "Model": stem_name,
                "Grid": grid_label,
                "Mode": mode,
                "BG": bg_type,
                "Stretch": float(stretch_val) if stretch_val is not None else 1.0,
                "Seed": int(seed_val) if seed_val is not None else -1,
                "Recipe": recipe,
                "Size": format_bytes(stat.st_size),
                "Updated": datetime.datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Raw Path": str(raw_path),
                "Nf Path": str(nf_path) if nf_path.exists() else "",
                "Step Stem": str(stem_path),
                "Base Stem": out_base,
                "NZ": int(nz),
                "NY": int(ny),
                "NX": int(nx),
                "Mtime": stat.st_mtime,
            }
        )

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def render_output_downloads(csv_path: str) -> None:
    csv_file = resolve_project_path(csv_path)
    csv_exists = csv_file.exists() and csv_file.is_file()
    cache_stats = get_preview_cache_stats()

    with st.expander("Downloads", icon=":material/download:"):
        st.caption(f"CSV: {display_project_path(csv_file)}")
        st.download_button(
            "Download CSV log",
            data=csv_file.read_bytes() if csv_exists else b"",
            file_name=csv_file.name,
            mime="text/csv",
            icon=":material/table_view:",
            disabled=not csv_exists,
        )
        if not csv_exists:
            st.caption("CSV log is not available yet.")

        st.caption(
            f"Cache: {cache_stats['path']} - {cache_stats['files']} files / "
            f"{format_bytes(int(cache_stats['bytes']))}"
        )
        if st.button(
            "Prepare cache ZIP",
            type="tertiary",
            icon=":material/archive:",
            width="content",
        ):
            zip_path = write_directory_zip_file(
                CACHE_DIR_NAME,
                f"{CACHE_DIR_NAME}.zip",
            )
            st.session_state.preview_cache_zip_path = str(zip_path)
            st.success(f"Prepared {display_project_path(zip_path)}.")

        zip_path_text = st.session_state.get("preview_cache_zip_path")
        if zip_path_text:
            zip_path = Path(zip_path_text)
            if zip_path.exists():
                st.download_button(
                    "Download prepared cache ZIP",
                    data=zip_path.read_bytes(),
                    file_name=zip_path.name,
                    mime="application/zip",
                    icon=":material/folder_zip:",
                )
        st.caption("Use Prepare cache ZIP again after cache changes.")


def _preview_cache_files() -> list[Path]:
    cache_dir = ensure_project_dir(CACHE_DIR_NAME)
    files: list[Path] = []
    for path in cache_dir.rglob("*"):
        if not path.is_file():
            continue
        files.append(path)
    return files


def get_preview_cache_stats() -> dict[str, int | str]:
    cache_dir = ensure_project_dir(CACHE_DIR_NAME)
    total_size = 0
    files = 0
    for path in _preview_cache_files():
        if path.name == QUEUE_STATE_FILENAME:
            continue
        try:
            total_size += path.stat().st_size
            files += 1
        except OSError:
            continue
    return {
        "path": str(cache_dir.relative_to(PROJECT_ROOT)),
        "files": files,
        "bytes": total_size,
    }


def _preview_cache_group_key(path_like: str | os.PathLike[str]) -> str:
    """Map any cache artifact path/stem to its parent model-group stem so files are evicted atomically."""
    name = Path(path_like).name
    for suffix in (
        "_slice.png",
        "_metrics.txt",
        "_gui.json",
        "_build.log",
        "_meta.nf",
        "_final.raw",
        ".phases.raw",
        ".raw",
        ".nf",
        ".vti",
        ".pv",
        ".arrow",
        ".vtm",
        ".pvd",
    ):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = re.sub(r"_L[0-9]+\.[0-9]+$", "", name)
    return name


def clear_runtime_preview_caches() -> None:
    """Clear in-memory @st.cache_data preview caches so RAM is freed immediately."""
    for fn_name in (
        "load_raw_voxel_grid",
        "get_encoded_voxel_grid_cached",
        "_extract_phase_mesh_cached",
        "_extract_phase_edges_cached",
        "load_and_generate_3d_figure",
    ):
        fn = globals().get(fn_name)
        if fn is not None and hasattr(fn, "clear"):
            try:
                fn.clear()
            except Exception:
                pass


def clear_preview_cache() -> tuple[int, int]:
    removed_files = 0
    removed_bytes = 0
    for path in _preview_cache_files():
        if path.name == QUEUE_STATE_FILENAME:
            continue
        try:
            size = path.stat().st_size
            path.unlink()
            removed_files += 1
            removed_bytes += size
        except OSError:
            continue
    cache_dir = ensure_project_dir(CACHE_DIR_NAME)
    for path in sorted(cache_dir.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass
    clear_runtime_preview_caches()
    return removed_files, removed_bytes


def enforce_preview_cache_limits(
    max_bytes: int = PREVIEW_CACHE_MAX_BYTES,
    max_age_seconds: int = PREVIEW_CACHE_MAX_AGE_SECONDS,
    protected_stems: Iterable[str | os.PathLike[str]] | None = None,
) -> tuple[int, int]:
    """
    Evict old preview cache artifacts in coherent model-group units (never splitting
    .raw from .nf/_gui.json/.vti) while protecting active models.
    """
    now = time.time()
    removed_files = 0
    removed_bytes = 0

    protected_keys = {
        _preview_cache_group_key(item)
        for item in (protected_stems or [])
        if item
    }

    groups: dict[str, dict[str, object]] = {}
    for path in _preview_cache_files():
        if path.name == QUEUE_STATE_FILENAME:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        gkey = _preview_cache_group_key(path)
        entry = groups.setdefault(
            gkey,
            {"mtime": 0.0, "bytes": 0, "files": []},
        )
        entry["mtime"] = max(float(entry["mtime"]), stat.st_mtime)
        entry["bytes"] = int(entry["bytes"]) + stat.st_size
        entry["files"].append((path, stat.st_size))  # type: ignore[union-attr]

    def _delete_group(entry: dict[str, object]) -> None:
        nonlocal removed_files, removed_bytes
        for file_path, fsize in entry["files"]:  # type: ignore[union-attr]
            try:
                file_path.unlink()
                removed_files += 1
                removed_bytes += int(fsize)
            except OSError:
                pass

    remaining: list[tuple[float, str, dict[str, object]]] = []
    for gkey, entry in groups.items():
        age = now - float(entry["mtime"])
        if (
            gkey not in protected_keys
            and max_age_seconds > 0
            and age > max_age_seconds
        ):
            _delete_group(entry)
            continue
        remaining.append((float(entry["mtime"]), gkey, entry))

    total_size = sum(int(entry["bytes"]) for _, _, entry in remaining)
    for _, gkey, entry in sorted(remaining, key=lambda item: item[0]):
        if total_size <= max_bytes:
            break
        if gkey in protected_keys:
            continue
        _delete_group(entry)
        total_size -= int(entry["bytes"])

    # Clean up any empty subdirectories (such as vtm/)
    cache_dir = ensure_project_dir(CACHE_DIR_NAME)
    for path in sorted(cache_dir.rglob("*"), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass

    if removed_files > 0:
        clear_runtime_preview_caches()

    return removed_files, removed_bytes


def render_preview_cache_controls(
    *,
    on_clear_all: Callable[[], None] | None = None,
    protected_stems: Iterable[str | os.PathLike[str]] | None = None,
) -> None:
    stats = get_preview_cache_stats()
    with st.expander("Preview cache", icon=":material/cached:"):
        st.caption(
            f"{stats['path']} - {stats['files']} files / "
            f"{format_bytes(int(stats['bytes']))}"
        )
        st.caption(
            "Auto cleanup removes whole model groups to stay under 512 MB and removes "
            "groups older than 7 days. Final simulation outputs are not deleted."
        )
        col1, col2 = st.columns(2)
        if col1.button(
            "Clean now",
            type="tertiary",
            icon=":material/cleaning_services:",
            width="content",
        ):
            count, size = enforce_preview_cache_limits(protected_stems=protected_stems)
            st.success(f"Removed {count} file(s), {format_bytes(size)}.")
        if col2.button(
            "Clear all",
            type="tertiary",
            icon=":material/delete:",
            width="content",
        ):
            count, size = clear_preview_cache()
            if on_clear_all is not None:
                on_clear_all()
            st.warning(f"Removed {count} file(s), {format_bytes(size)}.")
            st.rerun()


def clean_console_log(raw_bytes: bytes | None) -> str:
    if not raw_bytes:
        return ""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines: list[str] = []
    current_line = ""
    for char in text:
        if char == "\n":
            if current_line.strip():
                lines.append(current_line)
            current_line = ""
        elif char == "\r":
            current_line = ""
        else:
            current_line += char
    if current_line.strip():
        lines.append(current_line)
    return "\n".join(lines)


def get_file_mtime_ns(path_like: str | os.PathLike[str]) -> int:
    path = resolve_project_path(path_like)
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


# =============================================================================
# Voxel Loading, Quick Metrics, and Plotly 3D / 2D Visualization Engine
# =============================================================================

@st.cache_data(show_spinner=False, ttl="1h", max_entries=6)
def load_raw_voxel_grid(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
) -> np.ndarray:
    del file_mtime_ns
    path = resolve_project_path(raw_path)
    expected_size = int(nz) * int(ny) * int(nx)
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"RAW size mismatch: expected {expected_size} bytes, got {actual_size} bytes."
        )
    return np.fromfile(path, dtype=np.uint8).reshape((int(nz), int(ny), int(nx)))


@st.cache_data(show_spinner=False, ttl="1h", max_entries=6)
def get_encoded_voxel_grid_cached(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
) -> tuple[str, int]:
    """Load and gzip+base64 encode the full 1:1 uint8 grid once per file mtime for WebGL2 DDA."""
    try:
        from app.webgl2_voxel import encode_voxel_grid_gzip_b64
    except ModuleNotFoundError:
        from webgl2_voxel import encode_voxel_grid_gzip_b64

    final_grid = load_raw_voxel_grid(raw_path, nz, ny, nx, file_mtime_ns)
    return encode_voxel_grid_gzip_b64(final_grid, compresslevel=4)


def detect_streamlit_theme_mode() -> str:
    """Detect active Streamlit Light/Dark theme ('dark', 'light', or 'auto')."""
    try:
        ctx = getattr(st, "context", None)
        theme_obj = getattr(ctx, "theme", None)
        theme_type = getattr(theme_obj, "type", None)
        if isinstance(theme_type, str) and theme_type.lower() in ("dark", "light"):
            return theme_type.lower()
    except Exception:
        pass
    try:
        if hasattr(st, "get_option"):
            base = st.get_option("theme.base")
            if isinstance(base, str) and base.lower() in ("dark", "light"):
                return base.lower()
    except Exception:
        pass
    return "auto"


def build_webgl2_viewer_for_raw(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
    *,
    present_phases: Iterable[int],
    selected_phases: Iterable[int],
    filler_opacity: float = 1.0,
    interface_opacity: float = 0.65,
    matrix_opacity: float = 0.25,
    voxel_edge_mode: str = VOXEL_EDGE_CREASE,
    voxel_edge_tone: str = VOXEL_EDGE_TONE_SOFT,
    enable_ao: bool = True,
    show_rve_box: bool = True,
    slice_overlay: tuple[str, int] | None = None,
    camera_preset: str = "Isometric (Z up)",
    initial_clip: tuple[int, int, int, int, int, int] | None = None,
    initial_theme: str | None = None,
    storage_key: str = "",
    title: str = "microsimflow 3D Voxel Viewer",
    subtitle: str = "",
    standalone: bool = False,
    viewport_height_px: int = 680,
) -> tuple[str, int]:
    """Build the zero-dependency WebGL2 DDA viewer HTML and return (html_str, gz_bytes_len)."""
    try:
        from app.webgl2_voxel import build_webgl2_voxel_html
    except ModuleNotFoundError:
        from webgl2_voxel import build_webgl2_voxel_html

    resolved_theme = initial_theme if initial_theme else detect_streamlit_theme_mode()
    gz_b64, gz_len = get_encoded_voxel_grid_cached(
        raw_path, nz, ny, nx, file_mtime_ns
    )
    phase_list = sorted({int(p) for p in present_phases})
    phase_colors = {pid: get_phase_color(pid) for pid in phase_list}
    phase_labels = {pid: get_phase_label(pid) for pid in phase_list}
    html_str = build_webgl2_voxel_html(
        gz_b64,
        nz,
        ny,
        nx,
        present_phases=phase_list,
        selected_phases=selected_phases,
        phase_colors=phase_colors,
        phase_labels=phase_labels,
        filler_opacity=filler_opacity,
        interface_opacity=interface_opacity,
        matrix_opacity=matrix_opacity,
        voxel_edge_mode=voxel_edge_mode,
        voxel_edge_tone=voxel_edge_tone,
        enable_ao=enable_ao,
        show_rve_box=show_rve_box,
        slice_overlay=slice_overlay,
        camera_preset=camera_preset,
        initial_clip=initial_clip,
        initial_theme=resolved_theme,
        storage_key=storage_key,
        title=title,
        subtitle=subtitle,
        standalone=standalone,
        viewport_height_px=viewport_height_px,
    )
    return html_str, gz_len


def summarize_grid_quick(final_grid: np.ndarray) -> dict[str, object]:
    """Compute lightweight phase fractions and interface ratios directly from the grid."""
    total_voxels = int(final_grid.size)
    max_id = int(final_grid.max()) if total_voxels > 0 else 0
    counts = np.bincount(final_grid.ravel(), minlength=max(5, max_id + 1))
    present_phases = [int(pid) for pid in np.nonzero(counts)[0].tolist()]

    filler_voxels = int(counts[4:].sum()) if len(counts) > 4 else 0
    primary_voxels = int(counts[3]) if len(counts) > 3 else 0
    secondary_voxels = int(counts[2]) if len(counts) > 2 else 0

    phase_fractions = {
        pid: (float(counts[pid]) / total_voxels if total_voxels > 0 else 0.0)
        for pid in present_phases
    }
    return {
        "total_voxels": total_voxels,
        "present_phases": present_phases,
        "phase_counts": {pid: int(counts[pid]) for pid in present_phases},
        "phase_fractions": phase_fractions,
        "polymer_a_fraction": float(counts[0]) / total_voxels if total_voxels else 0.0,
        "polymer_b_fraction": float(counts[1]) / total_voxels if total_voxels else 0.0,
        "secondary_interface_fraction": float(secondary_voxels) / total_voxels if total_voxels else 0.0,
        "primary_interface_fraction": float(primary_voxels) / total_voxels if total_voxels else 0.0,
        "filler_total_fraction": float(filler_voxels) / total_voxels if total_voxels else 0.0,
        "contact_ratio": (float(primary_voxels) / filler_voxels) if filler_voxels > 0 else 0.0,
        "tunneling_ratio": (float(secondary_voxels) / filler_voxels) if filler_voxels > 0 else 0.0,
    }


def _greedy_merge_2d_mask(slice_2d: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Merge adjacent True cells in a 2D boolean slice into maximal rectangles (r0, r1, c0, c1)."""
    H, W = slice_2d.shape
    rects: list[tuple[int, int, int, int]] = []
    active: dict[tuple[int, int], tuple[int, int]] = {}
    padded = np.empty(W + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False

    for r in range(H):
        row = slice_2d[r]
        if not row.any():
            if active:
                for (c0, c1), (r0, r1) in active.items():
                    rects.append((r0, r1, c0, c1))
                active.clear()
            continue
        padded[1:-1] = row
        diffs = np.flatnonzero(padded[1:] != padded[:-1])
        starts = diffs[0::2]
        ends = diffs[1::2]
        new_active: dict[tuple[int, int], tuple[int, int]] = {}
        for c0, c1 in zip(starts.tolist(), ends.tolist()):
            key = (c0, c1)
            if key in active:
                r0, _ = active.pop(key)
                new_active[key] = (r0, r + 1)
            else:
                new_active[key] = (r, r + 1)
        for (c0, c1), (r0, r1) in active.items():
            rects.append((r0, r1, c0, c1))
        active = new_active

    for (c0, c1), (r0, r1) in active.items():
        rects.append((r0, r1, c0, c1))
    return rects


def extract_voxel_box_mesh(
    mask: np.ndarray,
    *,
    cap_boundaries: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Build a lightweight axis-aligned voxel-cube surface mesh using exposed-face culling
    and 2D greedy quad merging.
    Returns (verts, faces, face_dir_ids) where verts are in (Z, Y, X) and face_dir_ids
    encodes face orientation (0:+Z, 1:-Z, 2:+Y, 3:-Y, 4:+X, 5:-X) for crisp block shading.
    """
    if not np.any(mask):
        return None
    if not cap_boundaries and mask.all():
        return None

    pad_val = False if cap_boundaries else True
    p = np.pad(mask, 1, mode="constant", constant_values=pad_val)
    c = p[1:-1, 1:-1, 1:-1]

    directions = (
        (c & (~p[2:, 1:-1, 1:-1]), 0, +1, 0),  # 0: +Z
        (c & (~p[:-2, 1:-1, 1:-1]), 0, -1, 1),  # 1: -Z
        (c & (~p[1:-1, 2:, 1:-1]), 1, +1, 2),  # 2: +Y
        (c & (~p[1:-1, :-2, 1:-1]), 1, -1, 3),  # 3: -Y
        (c & (~p[1:-1, 1:-1, 2:]), 2, +1, 4),  # 4: +X
        (c & (~p[1:-1, 1:-1, :-2]), 2, -1, 5),  # 5: -X
    )

    quad_verts: list[np.ndarray] = []
    quad_faces: list[np.ndarray] = []
    quad_dirs: list[np.ndarray] = []
    v_offset = 0

    for fmask, axis, side, dir_id in directions:
        if not fmask.any():
            continue

        coords_list: list[tuple[int, int, int, int, int]] = []
        if axis == 0:
            for s in np.flatnonzero(fmask.any(axis=(1, 2))).tolist():
                zf = s + (1 if side > 0 else 0)
                for r0, r1, c0, c1 in _greedy_merge_2d_mask(fmask[s]):
                    coords_list.append((zf, r0, r1, c0, c1))
            if not coords_list:
                continue
            arr = np.asarray(coords_list, dtype=np.float32)
            zf, y0, y1, x0, x1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
            n = len(arr)
            verts = np.empty((n * 4, 3), dtype=np.float32)
            if side > 0:
                verts[0::4] = np.stack([zf, y0, x0], axis=1)
                verts[1::4] = np.stack([zf, y0, x1], axis=1)
                verts[2::4] = np.stack([zf, y1, x1], axis=1)
                verts[3::4] = np.stack([zf, y1, x0], axis=1)
            else:
                verts[0::4] = np.stack([zf, y0, x0], axis=1)
                verts[1::4] = np.stack([zf, y1, x0], axis=1)
                verts[2::4] = np.stack([zf, y1, x1], axis=1)
                verts[3::4] = np.stack([zf, y0, x1], axis=1)
        elif axis == 1:
            for s in np.flatnonzero(fmask.any(axis=(0, 2))).tolist():
                yf = s + (1 if side > 0 else 0)
                for r0, r1, c0, c1 in _greedy_merge_2d_mask(fmask[:, s, :]):
                    coords_list.append((yf, r0, r1, c0, c1))
            if not coords_list:
                continue
            arr = np.asarray(coords_list, dtype=np.float32)
            yf, z0, z1, x0, x1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
            n = len(arr)
            verts = np.empty((n * 4, 3), dtype=np.float32)
            if side > 0:
                verts[0::4] = np.stack([z0, yf, x0], axis=1)
                verts[1::4] = np.stack([z1, yf, x0], axis=1)
                verts[2::4] = np.stack([z1, yf, x1], axis=1)
                verts[3::4] = np.stack([z0, yf, x1], axis=1)
            else:
                verts[0::4] = np.stack([z0, yf, x0], axis=1)
                verts[1::4] = np.stack([z0, yf, x1], axis=1)
                verts[2::4] = np.stack([z1, yf, x1], axis=1)
                verts[3::4] = np.stack([z1, yf, x0], axis=1)
        else:
            for s in np.flatnonzero(fmask.any(axis=(0, 1))).tolist():
                xf = s + (1 if side > 0 else 0)
                for r0, r1, c0, c1 in _greedy_merge_2d_mask(fmask[:, :, s]):
                    coords_list.append((xf, r0, r1, c0, c1))
            if not coords_list:
                continue
            arr = np.asarray(coords_list, dtype=np.float32)
            xf, z0, z1, y0, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
            n = len(arr)
            verts = np.empty((n * 4, 3), dtype=np.float32)
            if side > 0:
                verts[0::4] = np.stack([z0, y0, xf], axis=1)
                verts[1::4] = np.stack([z0, y1, xf], axis=1)
                verts[2::4] = np.stack([z1, y1, xf], axis=1)
                verts[3::4] = np.stack([z1, y0, xf], axis=1)
            else:
                verts[0::4] = np.stack([z0, y0, xf], axis=1)
                verts[1::4] = np.stack([z1, y0, xf], axis=1)
                verts[2::4] = np.stack([z1, y1, xf], axis=1)
                verts[3::4] = np.stack([z0, y1, xf], axis=1)

        base = np.arange(n, dtype=np.int32) * 4 + v_offset
        tris = np.empty((n * 2, 3), dtype=np.int32)
        tris[0::2, 0] = base
        tris[0::2, 1] = base + 1
        tris[0::2, 2] = base + 2
        tris[1::2, 0] = base
        tris[1::2, 1] = base + 2
        tris[1::2, 2] = base + 3
        quad_verts.append(verts)
        quad_faces.append(tris)
        quad_dirs.append(np.full(n * 2, dir_id, dtype=np.uint8))
        v_offset += n * 4

    if not quad_verts:
        return None
    return np.vstack(quad_verts), np.vstack(quad_faces), np.concatenate(quad_dirs)


def extract_voxel_edges(
    mask: np.ndarray,
    *,
    cap_boundaries: bool = True,
    edge_mode: str = VOXEL_EDGE_CREASE,
    max_segments: int = 90000,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, bool]:
    """
    Extract collinear-merged voxel edge segments in local voxel coordinates (X, Y, Z).
    - VOXEL_EDGE_CREASE: 90-degree silhouette / convex / concave crease edges only.
    - VOXEL_EDGE_ALL: all exposed unit-voxel grid edges.
    Returns ((xs, ys, zs) | None, total_segments, exceeded_budget).
    """
    if edge_mode == VOXEL_EDGE_OFF or not np.any(mask):
        return None, 0, False
    if not cap_boundaries and mask.all():
        return None, 0, False

    pad_val = False if cap_boundaries else True
    p = np.pad(mask, 1, mode="constant", constant_values=pad_val)

    def _edge_mask_from_4(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        cnt = a.astype(np.uint8) + b.astype(np.uint8) + c.astype(np.uint8) + d.astype(np.uint8)
        if edge_mode == VOXEL_EDGE_ALL:
            return (cnt >= 1) & (cnt <= 3)
        return (cnt == 1) | (cnt == 3) | ((cnt == 2) & (a == d))

    # X-edges: (nz+1, ny+1, nx)
    ex = _edge_mask_from_4(
        p[:-1, :-1, 1:-1], p[1:, :-1, 1:-1], p[:-1, 1:, 1:-1], p[1:, 1:, 1:-1]
    )
    # Y-edges: (nz+1, ny, nx+1)
    ey = _edge_mask_from_4(
        p[:-1, 1:-1, :-1], p[1:, 1:-1, :-1], p[:-1, 1:-1, 1:], p[1:, 1:-1, 1:]
    )
    # Z-edges: (nz, ny+1, nx+1)
    ez = _edge_mask_from_4(
        p[1:-1, :-1, :-1], p[1:-1, 1:, :-1], p[1:-1, :-1, 1:], p[1:-1, 1:, 1:]
    )

    def _merge_runs_last_axis(arr_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a_dim, b_dim, l_dim = arr_3d.shape
        padded = np.zeros((a_dim, b_dim, l_dim + 2), dtype=np.bool_)
        padded[:, :, 1:-1] = arr_3d
        sa, sb, s_idx = np.nonzero((~padded[:, :, :-1]) & padded[:, :, 1:])
        _, _, e_idx = np.nonzero(padded[:, :, :-1] & (~padded[:, :, 1:]))
        return sa, sb, s_idx, e_idx

    xz, xy, xx0, xx1 = _merge_runs_last_axis(ex)
    yz, yx, yy0, yy1 = _merge_runs_last_axis(np.transpose(ey, (0, 2, 1)))
    zy, zx, zz0, zz1 = _merge_runs_last_axis(np.transpose(ez, (1, 2, 0)))

    total_segs = int(len(xz) + len(yz) + len(zy))
    if total_segs == 0:
        return None, 0, False
    if max_segments > 0 and total_segs > max_segments:
        return None, total_segs, True

    xs = np.full(total_segs * 3, np.nan, dtype=np.float32)
    ys = np.full(total_segs * 3, np.nan, dtype=np.float32)
    zs = np.full(total_segs * 3, np.nan, dtype=np.float32)

    off = 0
    nx_seg = len(xz)
    if nx_seg:
        sl = slice(off, off + nx_seg * 3, 3)
        sl1 = slice(off + 1, off + nx_seg * 3, 3)
        xs[sl] = xx0
        xs[sl1] = xx1
        ys[sl] = xy
        ys[sl1] = xy
        zs[sl] = xz
        zs[sl1] = xz
        off += nx_seg * 3

    ny_seg = len(yz)
    if ny_seg:
        sl = slice(off, off + ny_seg * 3, 3)
        sl1 = slice(off + 1, off + ny_seg * 3, 3)
        xs[sl] = yx
        xs[sl1] = yx
        ys[sl] = yy0
        ys[sl1] = yy1
        zs[sl] = yz
        zs[sl1] = yz
        off += ny_seg * 3

    nz_seg = len(zy)
    if nz_seg:
        sl = slice(off, off + nz_seg * 3, 3)
        sl1 = slice(off + 1, off + nz_seg * 3, 3)
        xs[sl] = zx
        xs[sl1] = zx
        ys[sl] = zy
        ys[sl1] = zy
        zs[sl] = zz0
        zs[sl1] = zz1

    return (xs, ys, zs), total_segs, False


@st.cache_data(show_spinner=False, ttl="1h", max_entries=32)
def _extract_phase_edges_cached(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
    phase_id: int,
    roi_bounds: tuple[int, int, int, int, int, int],
    stride: int,
    cap_boundaries: bool,
    mesh_step: int,
    edge_mode: str,
    max_segments: int = 90000,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int, bool]:
    """Extract cached world-coordinate voxel edge polylines for a single phase."""
    if edge_mode == VOXEL_EDGE_OFF:
        return None, 0, False
    final_grid = load_raw_voxel_grid(raw_path, nz, ny, nx, file_mtime_ns)
    z0, z1, y0, y1, x0, x1 = roi_bounds
    eff_step = max(1, int(stride)) * max(1, int(mesh_step))
    sub = final_grid[z0:z1:eff_step, y0:y1:eff_step, x0:x1:eff_step]
    mask = sub == int(phase_id)
    coords, n_segs, exceeded = extract_voxel_edges(
        mask,
        cap_boundaries=cap_boundaries,
        edge_mode=edge_mode,
        max_segments=max_segments,
    )
    if coords is None:
        return None, n_segs, exceeded

    xs, ys, zs = coords
    # Map local voxel corner coordinates back to full world space, preserving NaN breaks
    xs_w = np.where(np.isnan(xs), np.nan, np.minimum(x0 + xs * eff_step, float(x1))).astype(np.float32)
    ys_w = np.where(np.isnan(ys), np.nan, np.minimum(y0 + ys * eff_step, float(y1))).astype(np.float32)
    zs_w = np.where(np.isnan(zs), np.nan, np.minimum(z0 + zs * eff_step, float(z1))).astype(np.float32)
    return (xs_w, ys_w, zs_w), n_segs, False


@st.cache_data(show_spinner=False, ttl="1h", max_entries=32)
def _extract_phase_mesh_cached(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
    phase_id: int,
    roi_bounds: tuple[int, int, int, int, int, int],
    stride: int,
    cap_boundaries: bool,
    mesh_step: int,
    surface_style: str = SURFACE_STYLE_SMOOTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Extract a cached triangle mesh (and optional face direction IDs) for a single phase."""
    final_grid = load_raw_voxel_grid(raw_path, nz, ny, nx, file_mtime_ns)
    z0, z1, y0, y1, x0, x1 = roi_bounds
    step = max(1, int(stride))
    m_step = max(1, int(mesh_step))

    if surface_style == SURFACE_STYLE_VOXEL:
        eff_step = step * m_step
        sub = final_grid[z0:z1:eff_step, y0:y1:eff_step, x0:x1:eff_step]
        mask = sub == int(phase_id)
        box_mesh = extract_voxel_box_mesh(mask, cap_boundaries=cap_boundaries)
        if box_mesh is None:
            return None
        verts, faces, face_dirs = box_mesh
        verts_world = np.empty_like(verts, dtype=np.float32)
        verts_world[:, 0] = np.minimum(z0 + verts[:, 0] * eff_step, float(z1))
        verts_world[:, 1] = np.minimum(y0 + verts[:, 1] * eff_step, float(y1))
        verts_world[:, 2] = np.minimum(x0 + verts[:, 2] * eff_step, float(x1))
        return verts_world, faces, face_dirs

    sub = final_grid[z0:z1:step, y0:y1:step, x0:x1:step]
    mask = sub == int(phase_id)

    if not np.any(mask):
        return None
    if not cap_boundaries and (mask.all() or min(mask.shape) < 2):
        return None

    if cap_boundaries:
        vol = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
        if min(vol.shape) <= m_step + 1:
            m_step = 1
        verts, faces, _, _ = marching_cubes(
            vol.astype(np.float32), level=0.5, step_size=m_step
        )
        verts = verts - 1.0
        max_idx = np.array(
            [sub.shape[0] - 1, sub.shape[1] - 1, sub.shape[2] - 1],
            dtype=np.float32,
        )
        verts = np.clip(verts, 0.0, np.maximum(max_idx, 0.0))
    else:
        if min(mask.shape) <= m_step + 1:
            m_step = 1
        verts, faces, _, _ = marching_cubes(
            mask.astype(np.float32), level=0.5, step_size=m_step
        )

    verts_world = np.empty_like(verts, dtype=np.float32)
    verts_world[:, 0] = np.round(z0 + verts[:, 0] * step, 2)
    verts_world[:, 1] = np.round(y0 + verts[:, 1] * step, 2)
    verts_world[:, 2] = np.round(x0 + verts[:, 2] * step, 2)
    return verts_world, faces.astype(np.int32, copy=False), None


def _make_box_wireframe_trace(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    name: str,
    color: str = "#94a3b8",
    width: float = 2.0,
    dash: str = "solid",
    showlegend: bool = False,
) -> go.Scatter3d:
    xs = [
        x0, x1, x1, x0, x0, None,
        x0, x1, x1, x0, x0, None,
        x0, x0, None, x1, x1, None, x1, x1, None, x0, x0,
    ]
    ys = [
        y0, y0, y1, y1, y0, None,
        y0, y0, y1, y1, y0, None,
        y0, y0, None, y0, y0, None, y1, y1, None, y1, y1,
    ]
    zs = [
        z0, z0, z0, z0, z0, None,
        z1, z1, z1, z1, z1, None,
        z0, z1, None, z0, z1, None, z0, z1, None, z0, z1,
    ]
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line={"color": color, "width": width, "dash": dash},
        name=name,
        hoverinfo="skip",
        showlegend=showlegend,
    )


def _make_slice_plane_traces(
    axis: str,
    slice_idx: int,
    nz: int,
    ny: int,
    nx: int,
) -> list[go.BaseTraceType]:
    ax = axis.upper()
    if ax == "Z":
        z = float(slice_idx)
        px = [0.0, float(nx), float(nx), 0.0]
        py = [0.0, 0.0, float(ny), float(ny)]
        pz = [z, z, z, z]
    elif ax == "Y":
        y = float(slice_idx)
        px = [0.0, float(nx), float(nx), 0.0]
        py = [y, y, y, y]
        pz = [0.0, 0.0, float(nz), float(nz)]
    else:  # X
        x = float(slice_idx)
        px = [x, x, x, x]
        py = [0.0, float(ny), float(ny), 0.0]
        pz = [0.0, 0.0, float(nz), float(nz)]

    plane_mesh = go.Mesh3d(
        x=px,
        y=py,
        z=pz,
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="#38bdf8",
        opacity=0.14,
        name=f"Slice {ax}={slice_idx}",
        hoverinfo="skip",
        showlegend=False,
    )
    plane_outline = go.Scatter3d(
        x=px + [px[0]],
        y=py + [py[0]],
        z=pz + [pz[0]],
        mode="lines",
        line={"color": "#0284c7", "width": 3},
        name=f"Slice {ax}={slice_idx}",
        hoverinfo="skip",
        showlegend=True,
    )
    return [plane_mesh, plane_outline]


def compute_preview_roi_and_stride(
    nz: int,
    ny: int,
    nx: int,
    *,
    view_mode: str = "Full RVE",
    max_render_dim: int = 80,
    crop_size: int = 80,
    crop_center_pct: tuple[float, float, float] = (50.0, 50.0, 50.0),
) -> tuple[tuple[int, int, int, int, int, int], int]:
    """Compute (z0, z1, y0, y1, x0, x1) ROI bounds and integer stride."""
    if view_mode == "Detail Crop":
        def _axis_window(dim: int, size: int, pct: float) -> tuple[int, int]:
            w = max(4, min(dim, int(size)))
            center = int(round((pct / 100.0) * (dim - 1)))
            start = max(0, min(dim - w, center - w // 2))
            return start, start + w

        cz_pct, cy_pct, cx_pct = crop_center_pct
        z0, z1 = _axis_window(nz, crop_size, cz_pct)
        y0, y1 = _axis_window(ny, crop_size, cy_pct)
        x0, x1 = _axis_window(nx, crop_size, cx_pct)
        return (z0, z1, y0, y1, x0, x1), 1

    max_dim = max(nz, ny, nx)
    cap = max(24, int(max_render_dim))
    stride = max(1, int(np.ceil(max_dim / cap)))
    return (0, nz, 0, ny, 0, nx), stride


def build_advanced_3d_figure(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
    *,
    selected_phases: Iterable[int],
    surface_style: str = SURFACE_STYLE_SMOOTH,
    voxel_edge_mode: str = VOXEL_EDGE_CREASE,
    voxel_edge_tone: str = VOXEL_EDGE_TONE_SOFT,
    view_mode: str = "Full RVE",
    max_render_dim: int = 80,
    crop_size: int = 80,
    crop_center_pct: tuple[float, float, float] = (50.0, 50.0, 50.0),
    cap_boundaries: bool = True,
    mesh_step: int = 1,
    filler_opacity: float = 1.0,
    interface_opacity: float = 0.65,
    matrix_opacity: float = 0.25,
    flatshading: bool = False,
    show_rve_box: bool = True,
    slice_overlay: tuple[str, int] | None = None,
    camera_preset: str = "Isometric (Z up)",
    enable_hover: bool = False,
    triangle_budget: int = 220000,
    edge_segment_budget: int = 90000,
    height: int = 560,
) -> tuple[go.Figure | None, dict[str, object]]:
    """Build an interactive, multi-phase Plotly 3D figure with bright block shading & WebGL safeguards."""
    roi_bounds, stride = compute_preview_roi_and_stride(
        nz,
        ny,
        nx,
        view_mode=view_mode,
        max_render_dim=max_render_dim,
        crop_size=crop_size,
        crop_center_pct=crop_center_pct,
    )
    z0, z1, y0, y1, x0, x1 = roi_bounds

    # Render opaque phases first and translucent phases last to minimize WebGL sorting artifacts
    ordered_phases = sorted(
        {int(pid) for pid in selected_phases},
        key=lambda pid: (0 if pid >= 4 else (1 if pid in (2, 3) else 2), pid),
    )

    effective_mesh_step = max(1, int(mesh_step))
    auto_decimated = False
    is_voxel = surface_style == SURFACE_STYLE_VOXEL

    def _collect_meshes(
        m_step: int,
    ) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None]]:
        collected: list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None]] = []
        for pid in ordered_phases:
            mesh = _extract_phase_mesh_cached(
                raw_path,
                nz,
                ny,
                nx,
                file_mtime_ns,
                pid,
                roi_bounds,
                stride,
                cap_boundaries,
                m_step,
                surface_style,
            )
            if mesh is not None and len(mesh[1]) > 0:
                collected.append((pid, mesh[0], mesh[1], mesh[2]))
        return collected

    phase_meshes = _collect_meshes(effective_mesh_step)
    total_triangles = sum(int(len(faces)) for _, _, faces, _ in phase_meshes)

    # WebGL crash guard: if mesh exceeds triangle budget at step=1, automatically step down once
    if (
        triangle_budget > 0
        and effective_mesh_step == 1
        and total_triangles > int(triangle_budget)
    ):
        decimated = _collect_meshes(2)
        if decimated:
            phase_meshes = decimated
            effective_mesh_step = 2
            auto_decimated = True

    traces: list[go.BaseTraceType] = []
    total_vertices = 0
    total_triangles = 0
    total_edge_segments = 0
    edges_skipped_budget = False
    rendered_phases: list[int] = []

    use_flat = True if is_voxel else bool(flatshading)
    # Plotly gl-mesh3d interprets lightposition in camera/clip space (+x right, +y UP, z=0 front-mid).
    # Positive y ensures top (+Z) faces are brightly lit instead of falling into shadow.
    light_pos_cfg = {"x": 1000.0, "y": 2500.0, "z": 0.0}
    lighting_cfg = (
        {
            # High ambient + baked directional facecolor keeps stacked voxel cubes bright
            # and distinctly shaded from every camera angle without dark muddy shadows.
            "ambient": 0.90,
            "diffuse": 0.28,
            "specular": 0.06,
            "roughness": 0.65,
            "fresnel": 0.04,
        }
        if is_voxel
        else {
            "ambient": 0.68,
            "diffuse": 0.72,
            "specular": 0.22,
            "roughness": 0.45,
            "fresnel": 0.12,
        }
    )

    edge_traces: list[go.Scatter3d] = []
    remaining_edge_budget = int(edge_segment_budget) if edge_segment_budget > 0 else 0

    for pid, verts_world, faces, face_dirs in phase_meshes:
        if pid >= 4:
            opacity = float(filler_opacity)
        elif pid in (2, 3):
            opacity = float(interface_opacity)
        else:
            opacity = float(matrix_opacity)

        mesh_kwargs: dict[str, object] = {
            "x": verts_world[:, 2],
            "y": verts_world[:, 1],
            "z": verts_world[:, 0],
            "i": faces[:, 0],
            "j": faces[:, 1],
            "k": faces[:, 2],
            "opacity": opacity,
            "flatshading": use_flat,
            "lighting": lighting_cfg,
            "lightposition": light_pos_cfg,
            "name": get_phase_label(pid),
            "showlegend": True,
        }
        if is_voxel and face_dirs is not None:
            dir_palette = get_voxel_face_palette(pid)
            mesh_kwargs["facecolor"] = [dir_palette[int(d)] for d in face_dirs.tolist()]
        else:
            mesh_kwargs["color"] = get_phase_color(pid)

        if enable_hover:
            mesh_kwargs["hovertemplate"] = (
                f"<b>{get_phase_label(pid)}</b><br>"
                "X: %{x:.1f}, Y: %{y:.1f}, Z: %{z:.1f}<extra></extra>"
            )
        else:
            mesh_kwargs["hoverinfo"] = "skip"

        traces.append(go.Mesh3d(**mesh_kwargs))
        total_vertices += int(len(verts_world))
        total_triangles += int(len(faces))
        rendered_phases.append(pid)

        # Optional voxel edge emphasis (only for solid/semi-opaque phases so translucent matrix stays clean)
        if (
            is_voxel
            and voxel_edge_mode != VOXEL_EDGE_OFF
            and opacity >= 0.50
            and not edges_skipped_budget
        ):
            per_phase_cap = remaining_edge_budget if edge_segment_budget > 0 else 0
            edge_coords, n_segs, exceeded = _extract_phase_edges_cached(
                raw_path,
                nz,
                ny,
                nx,
                file_mtime_ns,
                pid,
                roi_bounds,
                stride,
                cap_boundaries,
                effective_mesh_step,
                voxel_edge_mode,
                per_phase_cap,
            )
            if exceeded:
                edges_skipped_budget = True
                edge_traces.clear()
                total_edge_segments = 0
            elif edge_coords is not None and n_segs > 0:
                exs, eys, ezs = edge_coords
                edge_width = get_voxel_edge_width(voxel_edge_mode, voxel_edge_tone)
                edge_traces.append(
                    go.Scatter3d(
                        x=exs,
                        y=eys,
                        z=ezs,
                        mode="lines",
                        line={
                            "color": get_voxel_edge_color(pid, voxel_edge_tone),
                            "width": edge_width,
                        },
                        name=f"{get_phase_label(pid)} edges",
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                total_edge_segments += int(n_segs)
                if edge_segment_budget > 0:
                    remaining_edge_budget = max(1, remaining_edge_budget - int(n_segs))

    stats: dict[str, object] = {
        "roi_bounds": roi_bounds,
        "stride": stride,
        "mesh_step": effective_mesh_step,
        "surface_style": surface_style,
        "voxel_edge_mode": voxel_edge_mode if is_voxel else VOXEL_EDGE_OFF,
        "voxel_edge_tone": voxel_edge_tone if is_voxel else "",
        "edge_segments": total_edge_segments,
        "edges_skipped_budget": edges_skipped_budget,
        "auto_decimated": auto_decimated,
        "vertices": total_vertices,
        "triangles": total_triangles,
        "rendered_phases": rendered_phases,
    }

    if not traces:
        return None, stats

    traces.extend(edge_traces)

    if show_rve_box:
        traces.append(
            _make_box_wireframe_trace(
                0.0,
                float(nx),
                0.0,
                float(ny),
                0.0,
                float(nz),
                name="RVE Bounds",
                color="#94a3b8",
                width=2.0,
                dash="solid",
                showlegend=False,
            )
        )
        if view_mode == "Detail Crop" and (
            (z0, z1, y0, y1, x0, x1) != (0, nz, 0, ny, 0, nx)
        ):
            traces.append(
                _make_box_wireframe_trace(
                    float(x0),
                    float(x1),
                    float(y0),
                    float(y1),
                    float(z0),
                    float(z1),
                    name="Crop ROI",
                    color="#f59e0b",
                    width=2.5,
                    dash="dash",
                    showlegend=True,
                )
            )

    if slice_overlay is not None:
        sl_axis, sl_idx = slice_overlay
        traces.extend(_make_slice_plane_traces(sl_axis, int(sl_idx), nz, ny, nx))

    camera = CAMERA_PRESETS.get(camera_preset, CAMERA_PRESETS["Isometric (Z up)"])
    x_range = [0.0, float(nx)] if show_rve_box else [float(x0), float(x1)]
    y_range = [0.0, float(ny)] if show_rve_box else [float(y0), float(y1)]
    z_range = [0.0, float(nz)] if show_rve_box else [float(z0), float(z1)]

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene={
            "aspectmode": "data",
            "xaxis": {"range": x_range, "title": "X (vx)", "showbackground": False},
            "yaxis": {"range": y_range, "title": "Y (vx)", "showbackground": False},
            "zaxis": {"range": z_range, "title": "Z (vx)", "showbackground": False},
            "camera": camera,
        },
        paper_bgcolor="rgba(148, 163, 184, 0.06)",
        uirevision=f"{camera_preset}_{surface_style}",
        margin={"l": 4, "r": 4, "b": 4, "t": 34},
        height=height,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
        },
    )
    return fig, stats


def build_3d_html_export(
    fig: go.Figure,
    *,
    title: str,
    subtitle: str = "",
    legend_html: str = "",
) -> str:
    """Export a responsive, tall-viewport standalone HTML page with a clear framed canvas."""
    export_fig = copy.deepcopy(fig)
    export_fig.update_layout(
        autosize=True,
        height=None,
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 6, "r": 6, "b": 6, "t": 40},
    )
    plot_div = export_fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        default_width="100%",
        default_height="100%",
        config={
            "responsive": True,
            "displaylogo": False,
        },
    )
    safe_title = html_lib.escape(title)
    safe_sub = html_lib.escape(subtitle)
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
    --canvas-bg: rgba(148, 163, 184, 0.07);
  }}
  body.dark {{
    --bg: #0f172a;
    --panel: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #64748b;
    --canvas-bg: rgba(148, 163, 184, 0.09);
  }}
  html, body {{
    margin: 0;
    padding: 0;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .page {{
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 12px 16px 16px 16px;
    box-sizing: border-box;
    gap: 10px;
  }}
  .header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px 16px;
    padding: 10px 14px;
    background: var(--panel);
    border: 1px solid rgba(100, 116, 139, 0.35);
    border-radius: 10px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 1.05rem;
    font-weight: 600;
  }}
  .title-block p {{
    margin: 2px 0 0 0;
    font-size: 0.82rem;
    color: var(--muted);
  }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .theme-btn {{
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid rgba(100, 116, 139, 0.5);
    background: transparent;
    color: var(--text);
    cursor: pointer;
    font-size: 0.82rem;
  }}
  .viewport-frame {{
    flex: 1 1 auto;
    width: 100%;
    height: calc(100vh - 125px);
    min-height: 760px;
    border: 2px solid var(--border);
    border-radius: 10px;
    background: var(--canvas-bg);
    box-sizing: border-box;
    overflow: hidden;
    position: relative;
  }}
  .viewport-frame > div,
  .viewport-frame .plotly-graph-div {{
    width: 100% !important;
    height: 100% !important;
  }}
</style>
</head>
<body>
  <div class="page">
    <div class="header">
      <div class="title-block">
        <h1>{safe_title}</h1>
        <p>{safe_sub}</p>
      </div>
      <div class="controls">
        {legend_html}
        <button class="theme-btn" onclick="document.body.classList.toggle('dark')">Toggle Dark/Light</button>
      </div>
    </div>
    <div class="viewport-frame">
      {plot_div}
    </div>
  </div>
</body>
</html>
"""


def build_2d_slice_figure(
    final_grid: np.ndarray,
    axis: str = "Z",
    slice_idx: int | None = None,
    *,
    height: int = 520,
) -> go.Figure:
    """Build a discrete-colored 2D slice figure along Z (XY), Y (XZ), or X (YZ)."""
    nz, ny, nx = final_grid.shape
    ax = axis.upper()
    if ax == "Z":
        idx = nz // 2 if slice_idx is None else max(0, min(nz - 1, int(slice_idx)))
        slice_2d = final_grid[idx, :, :]
        x_title, y_title = "X (vx)", "Y (vx)"
    elif ax == "Y":
        idx = ny // 2 if slice_idx is None else max(0, min(ny - 1, int(slice_idx)))
        slice_2d = final_grid[:, idx, :]
        x_title, y_title = "X (vx)", "Z (vx)"
    else:  # X
        idx = nx // 2 if slice_idx is None else max(0, min(nx - 1, int(slice_idx)))
        slice_2d = final_grid[:, :, idx]
        x_title, y_title = "Y (vx)", "Z (vx)"

    max_phase = max(4, int(final_grid.max()))
    n_bins = max_phase + 1
    colorscale: list[list[object]] = []
    for pid in range(n_bins):
        lo = pid / n_bins
        hi = (pid + 1) / n_bins
        c = get_phase_color(pid)
        colorscale.append([lo, c])
        colorscale.append([hi, c])

    fig = go.Figure(
        data=go.Heatmap(
            z=slice_2d,
            colorscale=colorscale,
            zmin=-0.5,
            zmax=max_phase + 0.5,
            showscale=False,
            hovertemplate=(
                f"{x_title}: %{{x}}<br>"
                f"{y_title}: %{{y}}<br>"
                "Phase ID: %{z}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis={
            "title": x_title,
            "constrain": "domain",
            "showline": True,
            "mirror": True,
            "linewidth": 1.5,
            "linecolor": "#64748b",
        },
        yaxis={
            "title": y_title,
            "scaleanchor": "x",
            "scaleratio": 1,
            "showline": True,
            "mirror": True,
            "linewidth": 1.5,
            "linecolor": "#64748b",
        },
        paper_bgcolor="rgba(148, 163, 184, 0.06)",
        margin={"l": 10, "r": 10, "b": 10, "t": 10},
        height=height,
    )
    return fig


def render_phase_legend_html(phase_ids: Iterable[int]) -> str:
    """Build compact inline HTML color badges for the phases present in a grid."""
    chips: list[str] = []
    for pid in sorted({int(p) for p in phase_ids}):
        color = get_phase_color(pid)
        label = get_phase_label(pid)
        chips.append(
            f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'margin-right:12px;margin-bottom:4px;font-size:0.85rem;">'
            f'<span style="display:inline-block;width:12px;height:12px;'
            f'border-radius:3px;background:{color};border:1px solid rgba(128,128,128,0.4);">'
            f"</span>{label}</span>"
        )
    return '<div style="display:flex;flex-wrap:wrap;align-items:center;">' + "".join(chips) + "</div>"


@st.cache_data(show_spinner=False, ttl="1h", max_entries=4)
def load_and_generate_3d_figure(
    raw_path: str,
    nz: int,
    ny: int,
    nx: int,
    file_mtime_ns: int,
    max_preview_dim: int = 80,
) -> tuple[go.Figure | None, np.ndarray]:
    """Legacy-compatible helper used by streamlit_importer.py."""
    final_grid = load_raw_voxel_grid(raw_path, nz, ny, nx, file_mtime_ns)
    unique_ids = np.unique(final_grid)
    filler_ids = [int(pid) for pid in unique_ids if int(pid) >= 4]
    if not filler_ids:
        return None, final_grid

    fig, _ = build_advanced_3d_figure(
        raw_path,
        nz,
        ny,
        nx,
        file_mtime_ns,
        selected_phases=filler_ids,
        view_mode="Detail Crop" if max(nz, ny, nx) > max_preview_dim else "Full RVE",
        max_render_dim=max_preview_dim,
        crop_size=max_preview_dim,
        crop_center_pct=(50.0, 50.0, 50.0),
        cap_boundaries=True,
        filler_opacity=1.0,
        show_rve_box=True,
        enable_hover=False,
        height=450,
    )
    return fig, final_grid


@st.cache_data(show_spinner=False, ttl="5m", max_entries=8)
def load_csv_log(csv_path: str, file_mtime_ns: int) -> pd.DataFrame:
    del file_mtime_ns
    path = resolve_project_path(csv_path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


# =============================================================================
# Dashboard Components
# =============================================================================

@st.dialog("HTML Report Preview", width="large")
def show_html_report_dialog(html_content: str) -> None:
    """Display the HTML report inside a modal dialog using native st.html."""
    st.html(html_content)


@st.fragment
def render_interactive_explorer(df: pd.DataFrame) -> None:
    """
    A lightweight, clean scatter plot explorer allowing selection of X, Y, and color axes.
    Decorated with @st.fragment so axis switching doesn't trigger a full app reload.
    """
    st.markdown("#### :material/scatter_plot: Metrics Explorer")
    st.caption("Select axes to explore the relationships between structure and properties.")

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) < 2:
        st.info("At least two numeric columns are needed for the scatter explorer.")
        return

    categorical_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    color_candidates = [c for c in categorical_cols if df[c].nunique() < 20]
    color_options = ["None"] + color_candidates

    default_x = numeric_cols.index("Filler_Frac") if "Filler_Frac" in numeric_cols else 0
    default_y = numeric_cols.index("Connectivity_Ratio") if "Connectivity_Ratio" in numeric_cols else min(1, len(numeric_cols) - 1)

    col_x, col_y, col_color = st.columns(3)
    x_axis = col_x.selectbox("X-axis", options=numeric_cols, index=default_x)
    y_axis = col_y.selectbox("Y-axis", options=numeric_cols, index=default_y)
    color_by = col_color.selectbox("Color by", options=color_options, index=0)

    chart_kwargs = {"x": x_axis, "y": y_axis}
    if color_by != "None":
        chart_kwargs["color"] = color_by

    st.scatter_chart(df, **chart_kwargs)


def render_csv_dashboard(csv_path: str, *, html_out: str | None = None) -> None:
    """Main rendering function for the unified dashboard."""
    path = resolve_project_path(csv_path)
    st.caption(f"CSV log path: `{display_project_path(path)}`")
    if not path.exists():
        st.info(
            "No CSV log found yet. Run at least one workflow step first.",
            icon=":material/info:",
        )
        return

    df = load_csv_log(str(path), get_file_mtime_ns(path))
    if df.empty:
        st.warning("The CSV log is empty.", icon=":material/warning:")
        return

    with st.container(horizontal=True):
        st.metric("Rows", f"{len(df):,}", border=True)
        st.metric("Columns", f"{len(df.columns):,}", border=True)
        if "Mode" in df.columns:
            st.metric("Modes", f"{df['Mode'].nunique():,}", border=True)
        if "Basename" in df.columns:
            st.metric("Models", f"{df['Basename'].nunique():,}", border=True)

    st.write("")

    if html_out:
        st.markdown("#### :material/description: HTML Report")
        html_path = resolve_project_path(html_out)
        with st.container(horizontal=True):
            if html_path.exists():
                html_data = html_path.read_text(encoding="utf-8")
                st.download_button(
                    "Download HTML",
                    data=html_data,
                    file_name=html_path.name,
                    mime="text/html",
                    icon=":material/download:",
                )
                if st.button("Preview in Dialog", icon=":material/visibility:"):
                    show_html_report_dialog(html_data)
            else:
                st.caption("Generate the HTML report first to download or preview.")
        st.write("")

    render_interactive_explorer(df)

    st.write("")

    st.markdown("#### :material/table: Raw Data")
    st.dataframe(df, hide_index=True)


def run_project_command(args: Iterable[str]) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.run(
        list(args),
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        check=False,
    )


def safe_base_from_final_raw(raw_path: str) -> str:
    raw_path_str = str(resolve_project_path(raw_path))
    suffix = "_final.raw"
    if raw_path_str.endswith(suffix):
        return raw_path_str[: -len(suffix)]
    if raw_path_str.endswith(".raw"):
        return raw_path_str[:-4]
    return raw_path_str


def read_grid_shape(nf_path: str | None, fallback_grid: int) -> tuple[int, int, int]:
    """Read grid dimensions (nz, ny, nx) from either JSON _meta.nf or chfem .nf."""
    if nf_path:
        path = resolve_project_path(nf_path)
        if path.exists():
            try:
                text = path.read_text(encoding="utf-8")
                stripped = text.lstrip()
                if stripped.startswith("{"):
                    meta = json.loads(text)
                    grid_size = meta.get("grid_size")
                    if isinstance(grid_size, list) and len(grid_size) == 3:
                        return tuple(int(x) for x in grid_size)  # type: ignore[return-value]
                else:
                    match = re.search(
                        r"%image_dimensions\s+(\d+)\s+(\d+)\s+(\d+)",
                        text,
                    )
                    if match:
                        nx, ny, nz = (
                            int(match.group(1)),
                            int(match.group(2)),
                            int(match.group(3)),
                        )
                        return (nz, ny, nx)
            except Exception:
                pass
    fallback = int(fallback_grid)
    return fallback, fallback, fallback


def render_html_iframe(html_content: str, *, height: int = 600) -> None:
    """Render an HTML document using st.iframe (with fallback for older Streamlit versions)."""
    if hasattr(st, "iframe"):
        st.iframe(html_content, height=height)
    else:
        import streamlit.components.v1 as components

        components.html(html_content, height=height, scrolling=False)


def parse_raw_shape(raw_shape: str) -> list[str]:
    parts = raw_shape.split()
    if len(parts) != 3:
        raise ValueError("RAW shape must contain exactly three integers: Z Y X.")
    values = [int(part) for part in parts]
    if any(value <= 0 for value in values):
        raise ValueError("RAW shape values must be positive integers.")
    return [str(value) for value in values]
