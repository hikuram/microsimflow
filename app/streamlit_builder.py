from __future__ import annotations

import datetime
import hashlib
import itertools
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    from app.ui_shared import (
        CACHE_DIR_NAME,
        CAMERA_PRESETS,
        PROJECT_ROOT,
        QUEUE_STATE_FILENAME,
        STATUS_COMPLETED,
        STATUS_ERROR,
        STATUS_EVICTED,
        result_index,
        slice_png,
        STATUS_INTERRUPTED,
        STATUS_PENDING,
        STATUS_RUNNING,
        SURFACE_STYLES,
        SURFACE_STYLE_SMOOTH,
        SURFACE_STYLE_VOXEL,
        SURFACE_STYLE_WEBGL2,
        VOXEL_EDGE_CREASE,
        VOXEL_EDGE_MODES,
        VOXEL_EDGE_OFF,
        VOXEL_EDGE_TONES,
        VOXEL_EDGE_TONE_SOFT,
        build_2d_slice_figure,
        build_3d_html_export,
        build_advanced_3d_figure,
        build_model_bundle_zip_bytes,
        build_webgl2_viewer_for_raw,
        compute_preview_roi_and_stride,
        format_bytes,
        clean_console_log,
        enforce_preview_cache_limits,
        ensure_project_dir,
        get_file_mtime_ns,
        get_phase_label,
        load_csv_log,
        load_raw_voxel_grid,
        read_grid_shape,
        render_csv_dashboard,
        render_html_iframe,
        render_output_downloads,
        render_phase_legend_html,
        render_preview_cache_controls,
        resolve_project_path,
        run_project_command,
        scan_cached_raw_models,
        summarize_grid_quick,
    )
except ModuleNotFoundError:
    from ui_shared import (
        CACHE_DIR_NAME,
        CAMERA_PRESETS,
        PROJECT_ROOT,
        QUEUE_STATE_FILENAME,
        STATUS_COMPLETED,
        STATUS_ERROR,
        STATUS_EVICTED,
        result_index,
        slice_png,
        STATUS_INTERRUPTED,
        STATUS_PENDING,
        STATUS_RUNNING,
        SURFACE_STYLES,
        SURFACE_STYLE_SMOOTH,
        SURFACE_STYLE_VOXEL,
        SURFACE_STYLE_WEBGL2,
        VOXEL_EDGE_CREASE,
        VOXEL_EDGE_MODES,
        VOXEL_EDGE_OFF,
        VOXEL_EDGE_TONES,
        VOXEL_EDGE_TONE_SOFT,
        build_2d_slice_figure,
        build_3d_html_export,
        build_advanced_3d_figure,
        build_model_bundle_zip_bytes,
        build_webgl2_viewer_for_raw,
        compute_preview_roi_and_stride,
        format_bytes,
        clean_console_log,
        enforce_preview_cache_limits,
        ensure_project_dir,
        get_file_mtime_ns,
        get_phase_label,
        load_csv_log,
        load_raw_voxel_grid,
        read_grid_shape,
        render_csv_dashboard,
        render_html_iframe,
        render_output_downloads,
        render_phase_legend_html,
        render_preview_cache_controls,
        resolve_project_path,
        run_project_command,
        scan_cached_raw_models,
        summarize_grid_quick,
    )

# Direct "streamlit run app/..." launches may only add app/ to sys.path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from pipeline.model_io import stretch_token
from app.webgl2_voxel import MAX_WEBGL_PHASES

QUEUE_COLUMNS = ["Recipe", "Stretch", "Seed", "Status"]
DEFAULT_FILLER_PARAMS = {
    "rigidfiber": "length=60:radius=2:mean_dir=0,0,1:kappa=0.0",
    "flake": "radius=10:thickness=2:mean_dir=0,0,1:kappa=0.0",
    "sphere": "radius=5",
    "irregfiber": "length=60:shape=bean:radius=5:ratio=0.5:mean_dir=0,0,1:kappa=0.0",
    "flexfiber": "length=90:radius=2:max_bend_deg=90:max_total_bends=10",
    "agglomerate": "num_fibers=5:length=90:radius=2:max_bend_deg=90:max_total_bends=10",
    "staggered": "radius=15:layer_thickness=2:min_layers=1:max_layers=4:max_offset_pct=30:mean_dir=0,0,1:kappa=0.0",
}
DEFAULT_FILLER_PROP_BY_MODE = {
    "thermal": "300.0",
    "electrical": "1e4",
    "mechanics": "1000.0_0.20",
    "permeability": "1000.0_0.20",
}

SUGGESTED_PARAMS_BY_TYPE = {
    "rigidfiber": ["length", "radius", "mean_dir", "kappa", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "flexfiber": ["length", "radius", "max_bend_deg", "max_total_bends", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "flake": ["radius", "thickness", "mean_dir", "kappa", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "sphere": ["radius", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "irregfiber": ["length", "shape", "radius", "ratio", "mean_dir", "kappa", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "agglomerate": ["num_fibers", "length", "radius", "max_bend_deg", "max_total_bends", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
    "staggered": ["radius", "layer_thickness", "min_layers", "max_layers", "max_offset_pct", "mean_dir", "kappa", "protrusion_coef", "attraction_retries", "target_phase", "prop"],
}

PARAM_DEFAULT_FALLBACKS = {
    "protrusion_coef": "0.0025",
    "attraction_retries": "0",
    "target_phase": "A",
}

def stage_key(stage_id: int, name: str) -> str:
    return f"filler_stage_{stage_id}_{name}"


def init_filler_stage(stage_id: int) -> None:
    filler_type_key = stage_key(stage_id, "type")
    params_key = stage_key(stage_id, "params")
    vf_min_key = stage_key(stage_id, "vf_min")
    vf_max_key = stage_key(stage_id, "vf_max")
    vf_steps_key = stage_key(stage_id, "vf_steps")

    default_type = "rigidfiber"
    st.session_state.setdefault(filler_type_key, default_type)
    st.session_state.setdefault(params_key, DEFAULT_FILLER_PARAMS[default_type])
    st.session_state.setdefault(vf_min_key, 0.05)
    st.session_state.setdefault(vf_max_key, 0.05)
    st.session_state.setdefault(vf_steps_key, 1)


def init_state() -> None:
    ensure_project_dir(CACHE_DIR_NAME)
    if not st.session_state.get("_preview_cache_gc_done", False):
        enforce_preview_cache_limits()
        st.session_state._preview_cache_gc_done = True
    if "recipe_queue" not in st.session_state:
        restored_df, restored_count = load_persisted_queue()
        st.session_state.recipe_queue = restored_df
        if restored_count > 0:
            st.session_state.setdefault(
                "last_queue_message",
                f"Recovered {restored_count} queue step(s) from previous session.",
            )
    st.session_state.setdefault("active_preview", None)
    st.session_state.setdefault("active_recovered_raw", None)
    st.session_state.setdefault("execution_logs", {})
    st.session_state.setdefault("last_queue_message", None)
    st.session_state.setdefault("filler_params_dict", DEFAULT_FILLER_PARAMS.copy())
    saved = st.session_state.get("_run_settings", {})
    st.session_state.setdefault("builder_physics_mode", saved.get("physics_mode", "electrical"))
    st.session_state.setdefault("builder_solver", saved.get("solver", "chfem"))
    st.session_state.setdefault(
        "builder_default_filler_prop",
        saved.get("default_prop", DEFAULT_FILLER_PROP_BY_MODE[st.session_state.builder_physics_mode or "electrical"]),
    )
    st.session_state.setdefault("filler_stage_ids", [0])
    st.session_state.setdefault("next_filler_stage_id", 1)
    for stage_id in st.session_state.filler_stage_ids:
        init_filler_stage(int(stage_id))


def on_builder_physics_mode_change() -> None:
    mode = st.session_state.builder_physics_mode or "electrical"
    default_prop = DEFAULT_FILLER_PROP_BY_MODE.get(mode, "1e4")
    st.session_state.builder_default_filler_prop = default_prop
    for key in ("prop_a", "prop_b", "prop_pri", "prop_sec"):
        st.session_state.pop("run_" + key, None)


def add_filler_stage() -> None:
    stage_id = int(st.session_state.next_filler_stage_id)
    st.session_state.filler_stage_ids.append(stage_id)
    st.session_state.next_filler_stage_id = stage_id + 1
    init_filler_stage(stage_id)


def remove_filler_stage(stage_id: int) -> None:
    if len(st.session_state.filler_stage_ids) <= 1:
        st.session_state.last_queue_message = "Keep at least one filler stage."
        return
    st.session_state.filler_stage_ids = [
        int(value)
        for value in st.session_state.filler_stage_ids
        if int(value) != int(stage_id)
    ]


def on_stage_filler_type_change(stage_id: int) -> None:
    type_key = stage_key(stage_id, "type")
    params_key = stage_key(stage_id, "params")
    filler_type = st.session_state.get(type_key) or "rigidfiber"
    st.session_state[params_key] = DEFAULT_FILLER_PARAMS.get(filler_type, "")


def reset_stage_params(stage_id: int) -> None:
    type_key = stage_key(stage_id, "type")
    params_key = stage_key(stage_id, "params")
    filler_type = st.session_state.get(type_key) or "rigidfiber"
    st.session_state[params_key] = DEFAULT_FILLER_PARAMS.get(filler_type, "")


def parse_param_entries(params: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for part in params.split(":"):
        item = part.strip()
        if not item:
            continue
        key, value = item.split("=", 1) if "=" in item else (item, "")
        entries.append((key.strip(), value.strip()))
    return entries


def get_existing_param_keys(params: str) -> set[str]:
    return {key for key, _ in parse_param_entries(params)}


def get_default_param_value(filler_type: str, param_name: str) -> str:
    for key, value in parse_param_entries(DEFAULT_FILLER_PARAMS.get(filler_type, "")):
        if key == param_name:
            return value

    if param_name == "prop":
        return normalize_prop_value(
            str(st.session_state.get("builder_default_filler_prop", ""))
        )

    return PARAM_DEFAULT_FALLBACKS.get(param_name, "")


def append_param_to_recipe(stage_id: int, param_name: str) -> None:
    if not param_name:
        return

    filler_type = st.session_state.get(stage_key(stage_id, "type")) or "rigidfiber"
    params_key = stage_key(stage_id, "params")
    current_val = st.session_state.get(params_key, "").strip()
    if param_name in get_existing_param_keys(current_val):
        return

    default_value = get_default_param_value(filler_type, param_name)
    new_entry = f"{param_name}={default_value}" if default_value else f"{param_name}="

    if current_val and not current_val.endswith(":"):
        st.session_state[params_key] = f"{current_val}:{new_entry}"
    else:
        st.session_state[params_key] = f"{current_val}{new_entry}"


def add_selected_param(stage_id: int) -> None:
    candidate_key = stage_key(stage_id, "param_candidate")
    selected_param = st.session_state.get(candidate_key)
    param_name = str(selected_param or "")
    if not param_name:
        return

    params_key = stage_key(stage_id, "params")
    current_params = st.session_state.get(params_key, "")
    if param_name in get_existing_param_keys(current_params):
        st.session_state[candidate_key] = None
        return

    append_param_to_recipe(stage_id, param_name)


def normalize_prop_value(value: str) -> str:
    return value.strip().replace(" ", "_")


def build_recipe_text(
    filler_type: str,
    volume_fraction: float,
    params: str,
) -> str:
    raw_parts = [part.strip() for part in params.split(":") if part.strip()]
    parts = []
    has_prop = False

    for part in raw_parts:
        if part.startswith("prop="):
            prop_value = normalize_prop_value(part.split("=", 1)[1])
            if prop_value:
                parts.append(f"prop={prop_value}")
                has_prop = True
        else:
            parts.append(part)

    if not has_prop:
        default_prop = normalize_prop_value(
            str(st.session_state.get("builder_default_filler_prop", ""))
        )
        if default_prop:
            parts.append(f"prop={default_prop}")

    recipe_prefix = f"{filler_type}:{volume_fraction:.4f}"
    if parts:
        return f"{recipe_prefix}:{':'.join(parts)}"
    return recipe_prefix


def build_stage_recipe(stage_id: int, volume_fraction: float) -> str:
    filler_type = st.session_state.get(stage_key(stage_id, "type")) or "rigidfiber"
    params = st.session_state.get(stage_key(stage_id, "params"), "").strip()
    return build_recipe_text(filler_type, volume_fraction, params)


def generate_and_add_sweep() -> None:
    stretch_min = float(st.session_state.sweep_s_min)
    stretch_max = float(st.session_state.sweep_s_max)
    if stretch_min > stretch_max:
        st.session_state.last_queue_message = (
            "Stretch min must be less than or equal to max."
        )
        return

    stage_ids = [int(value) for value in st.session_state.filler_stage_ids]
    vf_arrays = []
    for stage_id in stage_ids:
        vf_min = float(st.session_state[stage_key(stage_id, "vf_min")])
        vf_max = float(st.session_state[stage_key(stage_id, "vf_max")])
        vf_steps = int(st.session_state[stage_key(stage_id, "vf_steps")])
        if vf_min > vf_max:
            st.session_state.last_queue_message = (
                "Filler volume fraction min must be less than or equal to max."
            )
            return
        vf_arrays.append(np.linspace(vf_min, vf_max, vf_steps))

    stretches = np.linspace(
        stretch_min,
        stretch_max,
        int(st.session_state.sweep_s_steps),
    )
    seed_start = int(st.session_state.sweep_seed_start)
    seed_count = int(st.session_state.sweep_seed_count)

    new_rows = []
    for seed_offset in range(seed_count):
        current_seed = seed_start + seed_offset if seed_start >= 0 else materialize_random_seed()
        for stretch in stretches:
            for vf_tuple in itertools.product(*vf_arrays):
                recipes = [
                    build_stage_recipe(stage_id, float(vf))
                    for stage_id, vf in zip(stage_ids, vf_tuple, strict=True)
                    if float(vf) > 0
                ]
                if not recipes:
                    continue
                new_rows.append(
                    {
                        "Recipe": " ".join(recipes),
                        "Stretch": float(stretch),
                        "Seed": current_seed,
                        "Status": STATUS_PENDING,
                    }
                )

    if not new_rows:
        st.session_state.last_queue_message = "No sweep rows were generated."
        return

    added = pd.DataFrame(new_rows)
    queue = st.session_state.recipe_queue
    st.session_state.recipe_queue = added if queue.empty else pd.concat([queue, added], ignore_index=True)
    save_persisted_queue(st.session_state.recipe_queue)
    st.session_state.last_queue_message = f"Added {len(new_rows)} step(s) to the queue."


def clear_queue() -> None:
    st.session_state.recipe_queue = pd.DataFrame(columns=QUEUE_COLUMNS)
    st.session_state.active_preview = None
    st.session_state.execution_logs = {}
    save_persisted_queue(st.session_state.recipe_queue)
    st.session_state.last_queue_message = "Queue cleared."


def clear_log() -> None:
    st.session_state.execution_logs = {}


def render_page_header() -> None:
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.markdown("# :material/layers: microsimflow Builder")
        if st.button(":material/restart_alt: Reset", type="tertiary"):
            clear_persisted_queue()
            st.session_state.clear()
            st.rerun()
    st.caption("Design 3D microstructures and manage simulation sweeps.")


def render_queue_metrics(queue_df: pd.DataFrame) -> None:
    total = len(queue_df)
    completed = int((queue_df["Status"] == STATUS_COMPLETED).sum()) if total else 0
    running = int((queue_df["Status"] == STATUS_RUNNING).sum()) if total else 0
    errors = int((queue_df["Status"] == STATUS_ERROR).sum()) if total else 0
    interrupted = int((queue_df["Status"] == STATUS_INTERRUPTED).sum()) if total else 0
    pending = int((queue_df["Status"] == STATUS_PENDING).sum()) if total else 0
    with st.container(horizontal=True):
        st.metric("Total", f"{total:,}", border=True)
        st.metric("Pending", f"{pending:,}", border=True)
        if interrupted:
            st.metric("Interrupted", f"{interrupted:,}", border=True)
        st.metric("Running", f"{running:,}", border=True)
        evicted = int((queue_df["Status"] == STATUS_EVICTED).sum())
        if evicted:
            st.metric("Evicted", str(evicted), help="Result retained in CSV. Run selected step to rebuild.")
        st.metric("Completed", f"{completed:,}", border=True)
        st.metric("Errors", f"{errors:,}", border=True)


def _queue_state_file() -> Path:
    return ensure_project_dir(CACHE_DIR_NAME) / QUEUE_STATE_FILENAME


def clear_persisted_queue() -> None:
    """Remove the persisted queue file so Reset starts completely clean."""
    try:
        state_path = _queue_state_file()
        if state_path.exists():
            state_path.unlink()
    except OSError:
        pass


def format_step_label(idx: int, recipe: str, stretch: float, seed: int) -> str:
    return f"[{int(idx)}] {recipe} (L={stretch_token(stretch)}, Seed={int(seed)})"


def materialize_random_seed() -> int:
    """Draw a concrete reproducible non-negative seed when a queue row specifies Seed = -1."""
    return int(np.random.default_rng().integers(0, 2**31 - 1))


def save_persisted_queue(queue_df: pd.DataFrame) -> None:
    """Persist the builder queue to disk so a browser/WebGL crash never loses progress."""
    try:
        state_path = _queue_state_file()
        records: list[dict[str, object]] = []
        if queue_df is not None and not queue_df.empty:
            for _, row in queue_df.iterrows():
                raw_recipe = row.get("Recipe")
                if raw_recipe is None or pd.isna(raw_recipe):
                    continue
                recipe = str(raw_recipe).strip()
                if not recipe:
                    continue
                records.append(
                    {
                        "Recipe": recipe,
                        "Stretch": _safe_float(row.get("Stretch"), 1.0),
                        "Seed": _safe_int(row.get("Seed"), -1),
                        "Status": str(row.get("Status") or STATUS_PENDING),
                    }
                )
        tmp_path = state_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"settings": st.session_state.get("_run_settings", {}), "rows": records},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(state_path)
    except OSError as exc:
        st.warning(f"Could not persist the queue: {exc}")


def load_persisted_queue() -> tuple[pd.DataFrame, int]:
    """Restore queue from disk after a reload or crash; convert stale Running rows to Interrupted."""
    state_path = _queue_state_file()
    if not state_path.exists():
        return pd.DataFrame(columns=QUEUE_COLUMNS), 0
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            st.session_state._run_settings = raw.get("settings", {})
            raw = raw.get("rows", [])
        if not isinstance(raw, list) or not raw:
            return pd.DataFrame(columns=QUEUE_COLUMNS), 0
        cleaned: list[dict[str, object]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            recipe = str(item.get("Recipe", "")).strip()
            if not recipe:
                continue
            status = str(item.get("Status", STATUS_PENDING))
            if status == STATUS_RUNNING:
                status = STATUS_INTERRUPTED
            cleaned.append(
                {
                    "Recipe": recipe,
                    "Stretch": _safe_float(item.get("Stretch"), 1.0),
                    "Seed": _safe_int(item.get("Seed"), -1),
                    "Status": status,
                }
            )
        if not cleaned:
            return pd.DataFrame(columns=QUEUE_COLUMNS), 0
        queue = pd.DataFrame(cleaned, columns=QUEUE_COLUMNS)
        if not st.session_state.get("_run_settings"):
            queue.loc[queue.Status == STATUS_COMPLETED, "Status"] = STATUS_PENDING
            st.warning("Legacy queue has no saved settings. Verify the sidebar before running.")
        assign_queue_seeds(queue)
        return queue, len(cleaned)
    except Exception:
        return pd.DataFrame(columns=QUEUE_COLUMNS), 0


def write_step_sidecar_metadata(
    out_base: str,
    stretches: Sequence[float],
    *,
    recipe: str,
    seed: int,
    bg_type: str,
    physics_mode: str,
    solver: str,
    base_name: str,
) -> None:
    """Write lightweight _gui.json metadata next to generated .raw files for recovery browsing."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for s in stretches:
        step_stem = f"{out_base}_L{stretch_token(s)}"
        raw_path = resolve_project_path(f"{step_stem}.raw")
        if not raw_path.exists():
            continue
        meta_path = resolve_project_path(f"{step_stem}_gui.json")
        payload = {
            "recipe": str(recipe),
            "stretch": float(s),
            "seed": int(seed),
            "bg_type": str(bg_type),
            "physics_mode": str(physics_mode),
            "solver": str(solver),
            "base_name": str(base_name),
            "out_base": str(out_base),
            "step_stem": str(step_stem),
            "created_at": now_str,
        }
        try:
            meta_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass


def _safe_float(value: object, default: float = 1.0) -> float:
    if value is None or pd.isna(value):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: object, default: int = -1) -> int:
    if value is None or pd.isna(value):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def build_step_cache_base(
    base_name: str,
    recipe: str,
    seed: int,
    grid_size: int,
    base_rotation: int,
    stretch_axis: str,
    *,
    voxel_size: float = 1e-8,
    bg_type: str = "gyroid",
    phase_a_ratio: float = 0.5,
    feature_size: float = 10.0,
    diffusion_factor: float = 0.0,
    physics_mode: str = "electrical",
    void_phases_opt: str = "",
    poisson_ratio: float = 0.4,
    deformation_mode: str = "fine",
    tunnel_radius: int = 3,
    contact_radius: int = 1,
    fine_volume_tol: float = 0.01,
    fine_max_tilt_deg: float = 0.10,
    fine_ledger_cap: float = 0.01,
    result_options: dict | None = None,
) -> str:
    """Separate runs with different physics, solver or export settings."""
    norm_voids = (
        sorted({part.strip() for part in str(void_phases_opt).split(",") if part.strip()})
        if str(physics_mode) == "permeability"
        else []
    )
    sig_payload = {
        "result_options": result_options,
        "recipe": str(recipe).strip(),
        "seed": int(seed),
        "grid_size": int(grid_size),
        "voxel_size": float(voxel_size),
        "bg_type": str(bg_type),
        "base_rotation": int(base_rotation),
        "phase_a_ratio": float(phase_a_ratio),
        "feature_size": float(feature_size),
        "diffusion_factor": float(diffusion_factor),
        "physics_mode": str(physics_mode),
        "void_phases": norm_voids,
        "stretch_axis": str(stretch_axis),
        "poisson_ratio": float(poisson_ratio),
        "deformation_mode": str(deformation_mode),
        "tunnel_radius": int(tunnel_radius),
        "contact_radius": int(contact_radius),
        "fine_volume_tol": float(fine_volume_tol),
        "fine_max_tilt_deg": float(fine_max_tilt_deg),
        "fine_ledger_cap": float(fine_ledger_cap),
    }
    hash_str = hashlib.md5(
        json.dumps(sig_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    return os.path.join(CACHE_DIR_NAME, f"{base_name}_{hash_str}")


def group_queue_rows(
    queue_df: pd.DataFrame,
    *,
    only_pending: bool = False,
) -> list[dict[str, object]]:
    """
    Group queue rows by (Recipe, Seed) to reuse one RSA placement across stretch ratios.
    For random-seed rows (Seed < 0), repeating an already-seen stretch starts a new group
    so multiple random replicates stay independent instead of colliding.
    """
    grouped: list[dict[str, object]] = []
    lookup: dict[tuple[str, int], dict[str, object]] = {}
    random_active: dict[str, dict[str, object]] = {}

    for idx, row in queue_df.iterrows():
        if only_pending and row.get("Status") in (STATUS_COMPLETED, STATUS_EVICTED):
            continue
        raw_recipe = row.get("Recipe")
        if raw_recipe is None or pd.isna(raw_recipe):
            continue
        recipe_text = str(raw_recipe).strip()
        if not recipe_text:
            continue
        seed_val = _safe_int(row.get("Seed"), -1)
        stretch_val = _safe_float(row.get("Stretch"), 1.0)

        if seed_val < 0:
            cur = random_active.get(recipe_text)
            if cur is None or stretch_val in cur["stretches"]:  # type: ignore[operator]
                cur = {
                    "recipe": recipe_text,
                    "seed": seed_val,
                    "indices": [],
                    "stretches": [],
                }
                random_active[recipe_text] = cur
                grouped.append(cur)
            cur["indices"].append(idx)  # type: ignore[union-attr]
            cur["stretches"].append(stretch_val)  # type: ignore[union-attr]
        else:
            key = (recipe_text, seed_val)
            if key not in lookup:
                entry: dict[str, object] = {
                    "recipe": recipe_text,
                    "seed": seed_val,
                    "indices": [],
                    "stretches": [],
                }
                lookup[key] = entry
                grouped.append(entry)
            entry = lookup[key]
            entry["indices"].append(idx)  # type: ignore[union-attr]
            if stretch_val not in entry["stretches"]:  # type: ignore[operator]
                entry["stretches"].append(stretch_val)  # type: ignore[union-attr]
    return grouped


def assign_queue_seeds(queue: pd.DataFrame) -> None:
    """Resolve legacy and edited random groups before selected or batch execution."""
    for group in group_queue_rows(queue):
        if group["seed"] < 0:
            queue.loc[group["indices"], "Seed"] = materialize_random_seed()


def edited_rows(previous: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    queue = current.reindex(columns=QUEUE_COLUMNS).copy()
    for idx, row in queue.iterrows():
        if idx not in previous.index or any(
            pd.isna(row[k]) or row[k] != previous.at[idx, k] for k in ("Recipe", "Stretch", "Seed")
        ):
            queue.at[idx, "Status"] = STATUS_PENDING
    queue = queue.dropna(subset=["Recipe"]).reset_index(drop=True)
    queue["Stretch"] = queue["Stretch"].fillna(1.0)
    assign_queue_seeds(queue)
    return queue


def import_queue_rows_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extract Recipe, Stretch, Seed rows from a microsimflow results CSV."""
    if df.empty or "Recipe" not in df.columns:
        return pd.DataFrame(columns=QUEUE_COLUMNS)

    rows: list[dict[str, object]] = []
    for _, row in df.iterrows():
        recipe_raw = row.get("Recipe")
        if pd.isna(recipe_raw):
            continue
        recipe = str(recipe_raw).strip()
        if not recipe:
            continue

        stretch_val = 1.0
        for col in ("Stretch_Ratio", "Stretch"):
            if col in df.columns and pd.notna(row.get(col)):
                try:
                    stretch_val = float(row[col])
                    break
                except (TypeError, ValueError):
                    pass

        if not np.isfinite(stretch_val) or stretch_val <= 0:
            st.error(f"Import canceled. Invalid stretch ratio: {stretch_val}")
            return pd.DataFrame(columns=QUEUE_COLUMNS)
        seed_val = -1
        if "Seed" in df.columns and pd.notna(row.get("Seed")):
            seed_val = _safe_int(row.get("Seed"), -1)
        elif "Basename" in df.columns and pd.notna(row.get("Basename")):
            match = re.search(r"seed(\d+)", str(row["Basename"]))
            if match:
                seed_val = int(match.group(1))

        rows.append(
            {
                "Recipe": recipe,
                "Stretch": stretch_val,
                "Seed": seed_val,
                "Status": STATUS_PENDING,
            }
        )

    if not rows:
        return pd.DataFrame(columns=QUEUE_COLUMNS)
    queue = pd.DataFrame(rows, columns=QUEUE_COLUMNS)
    assign_queue_seeds(queue)
    return queue


def generate_batch_script(
    queue_df: pd.DataFrame,
    *,
    grid_size: int,
    voxel_size: float,
    bg_type: str,
    base_rotation: int,
    phase_a_ratio: float,
    feature_size: float,
    diffusion_factor: float,
    physics_mode: str,
    solver: str,
    csv_file_path: str,
    base_name: str,
    writer_opt: str,
    vti_fields_opt: str,
    prop_a: str,
    prop_b: str,
    prop_pri: str,
    prop_sec: str,
    tunnel_radius: int,
    contact_radius: int,
    poisson_ratio: float,
    stretch_axis: str,
    deformation_mode: str,
    fine_volume_tol: float,
    fine_max_tilt_deg: float,
    fine_ledger_cap: float,
    void_phases_opt: str,
    skip_structure_metrics: bool,
    advanced_metrics: bool,
) -> str:
    """Generate a standalone, grouped Python batch execution script from the current queue."""
    queue_df = queue_df.copy()
    assign_queue_seeds(queue_df)
    groups = group_queue_rows(queue_df, only_pending=False)
    tasks = [
        {
            "recipe": g["recipe"],
            "seed": g["seed"],
            "stretches": g["stretches"],
        }
        for g in groups
    ]
    tasks_json = json.dumps(tasks, indent=4)
    void_list = [
        part.strip()
        for part in str(void_phases_opt).split(",")
        if part.strip()
    ]
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    triple = '"' * 3
    tasks_indented = tasks_json.replace("\n", "\n    ")

    lines = [
        "#!/usr/bin/env python3",
        triple,
        f"Auto-generated by microsimflow Builder ({timestamp}).",
        "Groups steps by (Recipe, Seed) so heavy RSA placement runs once per group",
        "while evaluating all stretch ratios in a single pipeline invocation.",
        triple,
        "",
        "import os",
        "import subprocess",
        "import sys",
        "",
        "",
        'def get_next_result_dir(base_prefix: str = "result_batch_") -> str:',
        "    idx = 1",
        "    while True:",
        '        candidate = f"{base_prefix}{idx:02d}"',
        "        if not os.path.exists(candidate):",
        "            return candidate",
        "        idx += 1",
        "",
        "",
        "def run_batch() -> None:",
        f"    out_dir = get_next_result_dir({json.dumps(f'result_{base_name}_')})",
        "    os.makedirs(out_dir, exist_ok=True)",
        f"    csv_log = {json.dumps(csv_file_path)}",
        "",
        f"    tasks = {tasks_indented}",
        "",
        '    print(f"Created output directory: {out_dir}")',
        '    print(f"Running {len(tasks)} grouped recipe task(s). Logging to {csv_log!r}")',
        "",
        "    for idx, task in enumerate(tasks, start=1):",
        '        seed = int(task["seed"])',
        '        seed_suffix = f"_seed{seed}" if seed >= 0 else ""',
        f'        basename = os.path.join(out_dir, f"{base_name}_group_{{idx:03d}}{{seed_suffix}}")',
        '        stretch_args = [str(s) for s in task["stretches"]]',
        '        recipe_text = str(task["recipe"])',
        "        recipe_args = recipe_text.split()",
        "",
        "        cmd = [",
        '            sys.executable, "-m", "run_pipeline",',
        f'            "--size", {json.dumps(str(int(grid_size)))},',
        f'            "--voxel_size", {json.dumps(str(float(voxel_size)))},',
        f'            "--bg_type", {json.dumps(str(bg_type))},',
        f'            "--base_rotation", {json.dumps(str(int(base_rotation)))},',
        f'            "--phaseA_ratio", {json.dumps(str(float(phase_a_ratio)))},',
        f'            "--feature_size", {json.dumps(str(float(feature_size)))},',
        f'            "--diffusion_factor", {json.dumps(str(float(diffusion_factor)))},',
        f'            "--physics_mode", {json.dumps(str(physics_mode))},',
        f'            "--solver", {json.dumps(str(solver))},',
        '            "--basename", basename,',
        '            "--csv_log", csv_log,',
        f'            "--writer", {json.dumps(str(writer_opt))},',
        f'            "--vti_fields", {json.dumps(str(vti_fields_opt))},',
        f'            "--prop_A", {json.dumps(str(prop_a))},',
        f'            "--prop_B", {json.dumps(str(prop_b))},',
        f'            "--prop_inter2", {json.dumps(str(prop_sec))},',
        f'            "--prop_inter", {json.dumps(str(prop_pri))},',
        f'            "--tunnel_radius", {json.dumps(str(int(tunnel_radius)))},',
        f'            "--contact_radius", {json.dumps(str(int(contact_radius)))},',
        f'            "--stretch_axis", {json.dumps(str(stretch_axis))},',
        f'            "--poisson_ratio", {json.dumps(str(float(poisson_ratio)))},',
        f'            "--deformation_mode", {json.dumps(str(deformation_mode))},',
        f'            "--fine_volume_tol", {json.dumps(str(float(fine_volume_tol)))},',
        f'            "--fine_max_tilt_deg", {json.dumps(str(float(fine_max_tilt_deg)))},',
        f'            "--fine_ledger_cap", {json.dumps(str(float(fine_ledger_cap)))},',
        "        ]",
        "        if seed >= 0:",
        '            cmd.extend(["--seed", str(seed)])',
        f"        void_phases = {json.dumps(void_list)}",
        "        if void_phases:",
        '            cmd.extend(["--void_phases", *void_phases])',
        f"        if {repr(bool(skip_structure_metrics))}:",
        '            cmd.append("--skip_structure_metrics")',
        f"        if {repr(bool(advanced_metrics))}:",
        '            cmd.append("--advanced_metrics")',
        '        cmd.extend(["--stretch_ratios", *stretch_args])',
        '        cmd.extend(["--recipe", *recipe_args])',
        "",
        r'        print(f"\n[{idx}/{len(tasks)}] Running: {recipe_text} (stretches={stretch_args}, seed={seed})")',
        "        subprocess.run(cmd, check=True)",
        "",
        "",
        'if __name__ == "__main__":',
        "    run_batch()",
        "",
    ]
    return "\n".join(lines)


def lookup_csv_row_for_basename(
    csv_file_path: str,
    step_stem: str,
) -> dict[str, object] | None:
    """Return the most recent matching CSV row for a previewed model basename."""
    csv_path = resolve_project_path(csv_file_path)
    if not csv_path.exists():
        return None
    try:
        df = load_csv_log(str(csv_path), get_file_mtime_ns(csv_path))
    except Exception:
        return None
    if df.empty or "Basename" not in df.columns:
        return None

    return result_index(df).get(resolve_project_path(step_stem).resolve())


def run_cli_for_step(
    recipe: str,
    stretch: float | Sequence[float],
    seed: int,
    target_basename: str,
    *,
    grid_size: int,
    voxel_size: float,
    bg_type: str,
    base_rotation: int,
    phase_a_ratio: float,
    feature_size: float,
    diffusion_factor: float,
    physics_mode: str,
    solver: str,
    csv_file_path: str,
    writer_opt: str,
    vti_fields_opt: str,
    prop_a: str,
    prop_b: str,
    prop_pri: str,
    prop_sec: str,
    tunnel_radius: int,
    contact_radius: int,
    poisson_ratio: float,
    stretch_axis: str,
    deformation_mode: str,
    fine_volume_tol: float,
    fine_max_tilt_deg: float,
    fine_ledger_cap: float,
    void_phases_opt: str,
    skip_structure_metrics: bool,
    advanced_metrics: bool,
):
    cmd = [
        sys.executable,
        "-m",
        "run_pipeline",
        "--size",
        str(grid_size),
        "--voxel_size",
        str(voxel_size),
        "--bg_type",
        bg_type,
        "--base_rotation",
        str(base_rotation),
        "--phaseA_ratio",
        str(phase_a_ratio),
        "--feature_size",
        str(feature_size),
        "--diffusion_factor",
        str(diffusion_factor),
        "--physics_mode",
        physics_mode,
        "--solver",
        solver,
        "--basename",
        target_basename,
        "--csv_log",
        csv_file_path,
        "--writer",
        writer_opt,
        "--vti_fields",
        vti_fields_opt,
        "--prop_A",
        prop_a,
        "--prop_B",
        prop_b,
        "--prop_inter2",
        prop_sec,
        "--prop_inter",
        prop_pri,
        "--tunnel_radius",
        str(tunnel_radius),
        "--contact_radius",
        str(contact_radius),
        "--stretch_axis",
        stretch_axis,
        "--poisson_ratio",
        str(poisson_ratio),
        "--deformation_mode",
        deformation_mode,
        "--fine_volume_tol",
        str(fine_volume_tol),
        "--fine_max_tilt_deg",
        str(fine_max_tilt_deg),
        "--fine_ledger_cap",
        str(fine_ledger_cap),
        "--stretch_ratios",
        *(
            [str(float(s)) for s in stretch]
            if isinstance(stretch, Sequence) and not isinstance(stretch, (str, bytes))
            else [str(float(stretch))]
        ),
    ]
    if seed >= 0:
        cmd.extend(["--seed", str(seed)])
    if void_phases_opt:
        cmd.extend(
            ["--void_phases", *[part.strip() for part in void_phases_opt.split(",")]]
        )
    if skip_structure_metrics:
        cmd.append("--skip_structure_metrics")
    if advanced_metrics:
        cmd.append("--advanced_metrics")
    recipe_parts = [part.strip() for part in str(recipe).split() if part.strip()]
    if recipe_parts:
        cmd.append("--recipe")
        cmd.extend(recipe_parts)
    return run_project_command(cmd)


def render_model_viewer(
    *,
    title_label: str,
    step_stem: str,
    base_stem: str | None,
    raw_path: Path,
    nz: int,
    ny: int,
    nx: int,
    csv_file_path: str,
    writer_opt: str,
    widget_key_suffix: str,
) -> None:
    """Shared interactive 3D/2D microstructure viewer & exporter (used for queue & recovered models)."""
    with st.container(border=True):
        st.markdown(f"### :material/analytics: Visualization: {title_label}")
        if not raw_path.exists():
            st.info(
                "No geometry binary found for this model yet. Run the step first.",
                icon=":material/info:",
            )
            return
        if nz <= 0 or ny <= 0 or nx <= 0:
            st.error(
                "Could not determine grid dimensions for this .raw file (missing .nf metadata)."
            )
            return

        phases_path = raw_path.with_suffix(".phases.raw")
        if phases_path.is_file():
            raw_path = phases_path
        try:
            mtime_ns = get_file_mtime_ns(raw_path)
            final_grid = load_raw_voxel_grid(str(raw_path), nz, ny, nx, mtime_ns)
        except ValueError as exc:
            st.error(f"Voxel grid dimensions mismatch. {exc}")
            return

        nf_path = raw_path.with_suffix(".nf")
        if not phases_path.exists() and nf_path.is_file() and final_grid.max() <= 1:
            if re.search(r"%type_of_analysis\s+2\b", nf_path.read_text(errors="replace")):
                st.warning("Legacy permeability mask only (0 solid, 1 void). Original phase data unavailable.")
                bundle, _ = build_model_bundle_zip_bytes(step_stem, base_stem)
                st.download_button("Download legacy model", bundle, file_name=f"{raw_path.stem}.zip")
                return
        quick = summarize_grid_quick(final_grid)
        present_phases: list[int] = quick["present_phases"]  # type: ignore[assignment]
        csv_row = lookup_csv_row_for_basename(csv_file_path, step_stem)
        k_suf = hashlib.md5(f"{step_stem}_{widget_key_suffix}".encode("utf-8")).hexdigest()[:8]

        # --- Top Summary Metrics ---
        with st.container(horizontal=True):
            st.metric("Grid (X×Y×Z)", f"{nx}×{ny}×{nz}", border=True)
            st.metric(
                "Filler Vf",
                f"{float(quick['filler_total_fraction']) * 100:.2f}%",
                border=True,
            )
            st.metric(
                "Contact Ratio",
                f"{float(quick['contact_ratio']):.3f}",
                border=True,
            )
            st.metric(
                "Tunneling Ratio",
                f"{float(quick['tunneling_ratio']):.3f}",
                border=True,
            )
            if csv_row and pd.notna(csv_row.get("Connectivity_Ratio")):
                try:
                    st.metric(
                        "Connectivity",
                        f"{float(csv_row['Connectivity_Ratio']):.3f}",
                        border=True,
                    )
                except (TypeError, ValueError):
                    pass
            if csv_row and pd.notna(csv_row.get("chfem_Txx")):
                try:
                    st.metric(
                        "chfem Txx",
                        f"{float(csv_row['chfem_Txx']):.3g}",
                        border=True,
                    )
                except (TypeError, ValueError):
                    pass

        legend_html = render_phase_legend_html(present_phases)
        st.markdown(legend_html, unsafe_allow_html=True)

        # --- Primary 3D Controls ---
        ctrl_row1_c1, ctrl_row1_c2 = st.columns([1.9, 1.8])
        default_visible = [p for p in present_phases if p >= 4]
        if not default_visible:
            default_visible = [p for p in present_phases if p == 1] or present_phases[:1]

        with ctrl_row1_c1:
            selected_phases = st.pills(
                "Visible 3D phases",
                options=present_phases,
                default=default_visible,
                selection_mode="multi",
                format_func=get_phase_label,
                key=f"viz_phases_{k_suf}",
            )
        with ctrl_row1_c2:
            surface_style = (
                st.segmented_control(
                    "3D surface style",
                    SURFACE_STYLES,
                    default=SURFACE_STYLE_WEBGL2,
                    key=f"viz_style_{k_suf}",
                    help=(
                        "Voxel (WebGL2 1:1): zero-downsampling GPU raycaster (fastest for large RVEs). "
                        "Voxel (Box) / Smooth: Plotly triangle meshes."
                    ),
                )
                or SURFACE_STYLE_WEBGL2
            )

        is_webgl2_style = surface_style == SURFACE_STYLE_WEBGL2
        unsupported = [pid for pid in present_phases if pid >= MAX_WEBGL_PHASES]
        if is_webgl2_style and unsupported:
            st.warning(f"WebGL2 displays IDs 0–15. Hidden IDs: {unsupported}. Use Plotly or 2D to inspect them.")
        is_voxel_any = surface_style in (SURFACE_STYLE_VOXEL, SURFACE_STYLE_WEBGL2)

        ctrl_row2_c1, ctrl_row2_c2, ctrl_row2_c3, ctrl_row2_c4 = st.columns(
            [1.1, 1.1, 1.5, 1.0]
        )
        with ctrl_row2_c1:
            voxel_edge_mode = (
                st.segmented_control(
                    "Voxel edges",
                    VOXEL_EDGE_MODES,
                    default=VOXEL_EDGE_CREASE,
                    disabled=(not is_voxel_any),
                    key=f"viz_edges_{k_suf}",
                    help="Highlight 90° crease corners or all unit-voxel borders.",
                )
                or VOXEL_EDGE_CREASE
            )
        with ctrl_row2_c2:
            view_mode = (
                st.segmented_control(
                    "3D view mode",
                    ["Full RVE", "Detail Crop"],
                    default="Full RVE",
                    key=f"viz_mode_{k_suf}",
                )
                or "Full RVE"
            )
        with ctrl_row2_c3:
            max_render_dim = 80
            crop_size = 72
            crop_center_pct = (50.0, 50.0, 50.0)
            if view_mode == "Full RVE":
                if is_webgl2_style:
                    st.caption(
                        f"Native 1:1 GPU raycast ({nx}×{ny}×{nz}, zero downsampling). "
                        "Use the toolbar inside the 3D frame for live clip/AO/edges."
                    )
                else:
                    max_render_dim = int(
                        st.slider(
                            "Max Plotly resolution",
                            min_value=40,
                            max_value=144,
                            value=min(80, max(40, max(nz, ny, nx))),
                            step=8,
                            key=f"viz_res_{k_suf}",
                        )
                    )
            else:
                crop_size = int(
                    st.slider(
                        "Detail crop box (vx, 1:1)",
                        min_value=24,
                        max_value=min(160 if is_webgl2_style else 128, max(24, max(nz, ny, nx))),
                        value=min(72, max(24, min(nz, ny, nx))),
                        step=8,
                        key=f"viz_crop_sz_{k_suf}",
                    )
                )
        with ctrl_row2_c4:
            camera_preset = st.selectbox(
                "Camera preset",
                list(CAMERA_PRESETS.keys()),
                index=0,
                key=f"viz_cam_{k_suf}",
            )

        if view_mode == "Detail Crop":
            rc1, rc2, rc3 = st.columns(3)
            cx_pct = float(rc1.slider("Crop Center X (%)", 0, 100, 50, key=f"viz_cx_{k_suf}"))
            cy_pct = float(rc2.slider("Crop Center Y (%)", 0, 100, 50, key=f"viz_cy_{k_suf}"))
            cz_pct = float(rc3.slider("Crop Center Z (%)", 0, 100, 50, key=f"viz_cz_{k_suf}"))
            crop_center_pct = (cz_pct, cy_pct, cx_pct)

        with st.expander(
            "Appearance, opacity & WebGL performance options",
            icon=":material/tune:",
            expanded=False,
        ):
            op1, op2, op3 = st.columns(3)
            filler_opacity = float(
                op1.slider(
                    "Filler opacity",
                    0.1,
                    1.0,
                    1.0,
                    0.05,
                    key=f"viz_op_f_{k_suf}",
                    help="1.0 (opaque) avoids transparency sorting artifacts.",
                )
            )
            interface_opacity = float(
                op2.slider(
                    "Interface opacity",
                    0.1,
                    1.0,
                    0.65,
                    0.05,
                    key=f"viz_op_i_{k_suf}",
                )
            )
            matrix_opacity = float(
                op3.slider(
                    "Matrix (A/B) opacity",
                    0.05,
                    1.0,
                    0.25,
                    0.05,
                    key=f"viz_op_m_{k_suf}",
                )
            )
            tg1, tg2, tg3, tg4 = st.columns(4)
            cap_boundaries = bool(
                tg1.toggle(
                    "Cap cut faces",
                    value=True,
                    disabled=is_webgl2_style,
                    key=f"viz_cap_{k_suf}",
                    help="WebGL2 1:1 automatically caps clip faces.",
                )
            )
            show_rve_box = bool(
                tg2.toggle("RVE wireframe", value=True, key=f"viz_box_{k_suf}")
            )
            sync_slice_plane = bool(
                tg3.toggle("Show 2D slice in 3D", value=True, key=f"viz_sync_{k_suf}")
            )
            if is_webgl2_style:
                enable_voxel_ao = bool(
                    tg4.toggle(
                        "Voxel Ambient Occlusion",
                        value=True,
                        key=f"viz_ao_{k_suf}",
                        help="Adds soft crevice shading between adjacent voxel blocks.",
                    )
                )
                flatshading = True
            else:
                enable_voxel_ao = True
                flatshading = bool(
                    tg4.toggle(
                        "Flat shading",
                        value=(surface_style == SURFACE_STYLE_VOXEL),
                        disabled=(surface_style == SURFACE_STYLE_VOXEL),
                        key=f"viz_flat_{k_suf}",
                        help="Always enabled in Voxel (Box) style for crisp cube edges.",
                    )
                )
            pf1, pf2, pf3, pf4 = st.columns([1.2, 1.0, 1.1, 1.1])
            voxel_edge_tone = pf1.selectbox(
                "Voxel edge tone",
                VOXEL_EDGE_TONES,
                index=0,
                disabled=(not is_voxel_any or voxel_edge_mode == VOXEL_EDGE_OFF),
                key=f"viz_edge_tone_{k_suf}",
                help=(
                    "Soft (Bright): clean zoomed-out look. "
                    "Highlight (Light): bright bevel lines. "
                    "Crisp (Dark): stronger edges for close-up zoom."
                ),
            )
            mesh_quality = pf2.selectbox(
                "Mesh step (Plotly)",
                [1, 2],
                index=0,
                disabled=is_webgl2_style,
                format_func=lambda x: "1 (Fine)" if x == 1 else "2 (Fast / Light)",
                key=f"viz_mstep_{k_suf}",
            )
            auto_budget = bool(
                pf3.toggle(
                    "Plotly triangle guard (220k)",
                    value=True,
                    disabled=is_webgl2_style,
                    key=f"viz_guard_{k_suf}",
                    help="Automatically steps down Plotly mesh density if triangles exceed 220k.",
                )
            )
            enable_hover = bool(
                pf4.toggle(
                    "Plotly 3D hover (heavier)",
                    value=False,
                    disabled=is_webgl2_style,
                    key=f"viz_hover_{k_suf}",
                    help="Keep OFF for large models in Plotly mode.",
                )
            )

        # --- Synchronized 3D + 2D Framed Viewports ---
        col_3d, col_2d = st.columns([1.35, 1.0])

        def _render_2d_controls_and_plot() -> tuple[str, int]:
            st.markdown("**2D voxel slice explorer**")
            axis_label = (
                st.segmented_control(
                    "Slice plane",
                    ["Z (XY)", "Y (XZ)", "X (YZ)"],
                    default="Z (XY)",
                    key=f"viz_axis_{k_suf}",
                )
                or "Z (XY)"
            )
            s_axis = axis_label.split()[0]
            a_dim = {"Z": nz, "Y": ny, "X": nx}[s_axis]
            s_idx = int(
                st.slider(
                    f"{s_axis}-index",
                    0,
                    max(0, a_dim - 1),
                    a_dim // 2,
                    key=f"viz_sl_{s_axis}_{k_suf}",
                )
            )
            fig_2d = build_2d_slice_figure(
                final_grid,
                axis=s_axis,
                slice_idx=s_idx,
                height=580,
            )
            with st.container(border=True):
                st.plotly_chart(fig_2d)
            st.download_button(
                "Current 2D slice (.png)", data=slice_png(final_grid, s_axis, s_idx),
                file_name=f"{Path(step_stem).name}_{s_axis}{s_idx}.png",
                mime="image/png", on_click="ignore", icon=":material/download:",
            )
            return s_axis, s_idx

        slice_axis = "Z"
        slice_idx = nz // 2
        with col_2d:
            if sync_slice_plane:
                slice_axis, slice_idx = _render_2d_controls_and_plot()
            else:
                # Independent fragment: scrubbing 2D slices never remounts the 3D WebGL2 iframe
                @st.fragment
                def _isolated_2d_slice_fragment() -> None:
                    _render_2d_controls_and_plot()

                _isolated_2d_slice_fragment()

        fig_3d = None
        mesh_stats: dict[str, object] = {}
        clip_bounds = None
        subtitle_w2 = (
            f"Grid {nx}×{ny}×{nz} (1:1 Native Voxel DDA) | "
            f"Filler Vf: {float(quick['filler_total_fraction']) * 100:.2f}%"
        )

        with col_3d:
            st.markdown("**3D interactive microstructure**")
            if not selected_phases:
                st.info("Select at least one phase above to render in 3D.")
            elif is_webgl2_style:
                if view_mode == "Detail Crop":
                    clip_bounds, _ = compute_preview_roi_and_stride(
                        nz,
                        ny,
                        nx,
                        view_mode="Detail Crop",
                        crop_size=crop_size,
                        crop_center_pct=crop_center_pct,
                    )
                with st.spinner("Packing 1:1 3D voxel texture for WebGL2..."):
                    embed_html, gz_len = build_webgl2_viewer_for_raw(
                        str(raw_path),
                        nz,
                        ny,
                        nx,
                        mtime_ns,
                        present_phases=present_phases,
                        selected_phases=selected_phases,
                        filler_opacity=filler_opacity,
                        interface_opacity=interface_opacity,
                        matrix_opacity=matrix_opacity,
                        voxel_edge_mode=voxel_edge_mode,
                        voxel_edge_tone=voxel_edge_tone,
                        enable_ao=enable_voxel_ao,
                        show_rve_box=show_rve_box,
                        slice_overlay=(slice_axis, slice_idx) if sync_slice_plane else None,
                        camera_preset=camera_preset,
                        initial_clip=clip_bounds,
                        storage_key=k_suf,
                        title=title_label,
                        subtitle=subtitle_w2,
                        standalone=False,
                        viewport_height_px=680,
                    )
                render_html_iframe(embed_html, height=690)
                st.caption(
                    f"WebGL2 3D-Texture DDA (1:1 exact voxels, 0 triangles) | "
                    f"Grid: {nx}×{ny}×{nz} | Compressed payload: {format_bytes(gz_len)} | "
                    f"Distance-faded edges + Voxel AO"
                )
            else:
                with st.spinner("Building 3D mesh..."):
                    fig_3d, mesh_stats = build_advanced_3d_figure(
                        str(raw_path),
                        nz,
                        ny,
                        nx,
                        mtime_ns,
                        selected_phases=selected_phases,
                        surface_style=surface_style,
                        voxel_edge_mode=voxel_edge_mode,
                        voxel_edge_tone=voxel_edge_tone,
                        view_mode=view_mode,
                        max_render_dim=max_render_dim,
                        crop_size=crop_size,
                        crop_center_pct=crop_center_pct,
                        cap_boundaries=cap_boundaries,
                        mesh_step=int(mesh_quality),
                        filler_opacity=filler_opacity,
                        interface_opacity=interface_opacity,
                        matrix_opacity=matrix_opacity,
                        flatshading=flatshading,
                        show_rve_box=show_rve_box,
                        slice_overlay=(slice_axis, slice_idx) if sync_slice_plane else None,
                        camera_preset=camera_preset,
                        enable_hover=enable_hover,
                        triangle_budget=220000 if auto_budget else 0,
                        height=640,
                    )
                if fig_3d is not None:
                    with st.container(border=True):
                        st.plotly_chart(fig_3d)
                    roi = mesh_stats["roi_bounds"]
                    tri_count = int(mesh_stats["triangles"])
                    edge_count = int(mesh_stats.get("edge_segments", 0))
                    edge_info = f" | {edge_count:,} edge segs" if edge_count > 0 else ""
                    st.caption(
                        f"Style: {mesh_stats['surface_style']} | "
                        f"{tri_count:,} triangles / {int(mesh_stats['vertices']):,} vertices{edge_info} "
                        f"(stride={mesh_stats['stride']}, mesh_step={mesh_stats['mesh_step']}, "
                        f"ROI X:{roi[4]}-{roi[5]}, Y:{roi[2]}-{roi[3]}, Z:{roi[0]}-{roi[1]})"
                    )
                    if mesh_stats.get("edges_skipped_budget"):
                        st.info(
                            "Voxel edge lines were skipped because the segment count exceeded the WebGL safety budget. "
                            "Switch to 'Voxel (WebGL2 1:1)' or 'Detail Crop' for edge rendering without limits.",
                            icon=":material/shield:",
                        )
                    if mesh_stats.get("auto_decimated"):
                        st.info(
                            "Plotly triangle guard automatically used mesh_step=2 to keep camera orbiting stable. "
                            "Switch to 'Voxel (WebGL2 1:1)' for full 1:1 resolution at 60 FPS.",
                            icon=":material/shield:",
                        )
                    elif tri_count > 250000:
                        st.warning(
                            f"High triangle count ({tri_count:,}). Switch to 'Voxel (WebGL2 1:1)' or lower "
                            "Max Plotly resolution to prevent browser WebGL crashes during continuous rotation.",
                            icon=":material/warning:",
                        )
                else:
                    st.warning(
                        "Selected phases have no visible surfaces in the current ROI."
                    )

        # --- Lazy Model Export Bar (own fragment: toggling never remounts 3D iframe or zips on every rerun) ---
        st.divider()

        @st.fragment
        def _model_export_fragment() -> None:
            show_exports = st.toggle(
                "Prepare export downloads (3D HTML / Grid / Model Bundle ZIP)",
                value=False,
                key=f"viz_export_open_{k_suf}",
                help="Builds downloadable files on demand to keep 3D/2D exploration fast.",
            )
            if not show_exports:
                return

            ext_map = {"vti": "vti", "zstd": "pv", "arrow": "arrow"}
            grid_ext = ext_map.get(writer_opt, "vti")
            grid_out_path = resolve_project_path(f"{step_stem}.{grid_ext}")
            if not grid_out_path.exists():
                for fallback_ext in ("vti", "pv", "arrow"):
                    cand = resolve_project_path(f"{step_stem}.{fallback_ext}")
                    if cand.exists():
                        grid_out_path = cand
                        grid_ext = fallback_ext
                        break

            exp_col1, exp_col2, exp_col3 = st.columns(3)
            with exp_col1:
                if is_webgl2_style and selected_phases:
                    w2_html, _ = build_webgl2_viewer_for_raw(
                        str(raw_path),
                        nz,
                        ny,
                        nx,
                        mtime_ns,
                        present_phases=present_phases,
                        selected_phases=selected_phases,
                        filler_opacity=filler_opacity,
                        interface_opacity=interface_opacity,
                        matrix_opacity=matrix_opacity,
                        voxel_edge_mode=voxel_edge_mode,
                        voxel_edge_tone=voxel_edge_tone,
                        enable_ao=enable_voxel_ao,
                        show_rve_box=show_rve_box,
                        slice_overlay=(slice_axis, slice_idx) if sync_slice_plane else None,
                        camera_preset=camera_preset,
                        initial_clip=clip_bounds,
                        title=title_label,
                        subtitle=subtitle_w2,
                        standalone=True,
                    )
                    html_3d_bytes = w2_html.encode("utf-8")
                    html_btn_label = "3D Offline HTML (WebGL2)"
                    html_ready = True
                elif fig_3d is not None:
                    subtitle = (
                        f"Grid {nx}×{ny}×{nz} | Style: {mesh_stats.get('surface_style', surface_style)} | "
                        f"Filler Vf: {float(quick['filler_total_fraction']) * 100:.2f}% | "
                        f"{int(mesh_stats.get('triangles', 0)):,} triangles"
                    )
                    html_3d_bytes = build_3d_html_export(
                        fig_3d,
                        title=title_label,
                        subtitle=subtitle,
                        legend_html=legend_html,
                    ).encode("utf-8")
                    html_btn_label = "3D Interactive HTML"
                    html_ready = True
                else:
                    html_3d_bytes = b""
                    html_btn_label = "3D Interactive HTML"
                    html_ready = False
                st.download_button(
                    html_btn_label,
                    data=html_3d_bytes,
                    file_name=f"{Path(step_stem).name}_3d.html",
                    mime="text/html",
                    icon=":material/view_in_ar:",
                    disabled=not html_ready,
                    width="stretch",
                )
            with exp_col2:
                st.download_button(
                    f"3D Grid (.{grid_ext})",
                    data=grid_out_path.read_bytes() if grid_out_path.exists() else b"",
                    file_name=grid_out_path.name,
                    mime="application/octet-stream",
                    icon=":material/deployed_code:",
                    disabled=not grid_out_path.exists(),
                    width="stretch",
                )
            with exp_col3:
                bundle_bytes, bundle_files = build_model_bundle_zip_bytes(
                    step_stem, base_stem
                )
                st.download_button(
                    f"Model Bundle (.zip, {len(bundle_files)})",
                    data=bundle_bytes,
                    file_name=f"{Path(step_stem).name}_bundle.zip",
                    mime="application/zip",
                    icon=":material/folder_zip:",
                    disabled=len(bundle_files) == 0,
                    width="stretch",
                )

        _model_export_fragment()

def render_builder() -> None:
    init_state()
    saved = st.session_state.get("_run_settings", {})

    with st.sidebar:
        st.markdown("### :material/settings: Global settings")
        with st.container(border=True):
            grid_col, voxel_col = st.columns(2)
            grid_size = grid_col.number_input(
                "Grid size",
                value=saved.get("grid_size", 100),
                step=10,
                min_value=10,
                key="run_grid_size",
            )
            voxel_size = voxel_col.number_input(
                "Voxel size (m)",
                value=saved.get("voxel_size", 1e-8),
                format="%.1e",
                key="run_voxel_size",
            )
            bg_type = st.segmented_control(
                "Background type",
                [
                    "single",
                    "gyroid",
                    "lamellar",
                    "cylinder",
                    "bcc",
                    "sea_island",
                    "island_sea",
                ],
                default=saved.get("bg_type", "gyroid"),
                key="run_bg_type",
            )

            base_rot_label = st.selectbox(
                "Base rotation",
                options=["0 (None)", "1 (YZX)", "2 (ZXY)"],
                index=saved.get("base_rotation", 0),
                help="Rotates the base background structure before filler placement.",
                key="run_base_rot_label",
            )
            base_rotation = int(base_rot_label.split()[0])

            phase_a_ratio = st.slider("Background ratio A", 0.1, 0.9, saved.get("phase_a_ratio", 0.5), key="run_phase_a_ratio")

            feat_col, diff_col = st.columns(2)
            feature_size = feat_col.number_input(
                "Feature size (px)",
                value=saved.get("feature_size", 10.0),
                min_value=1.0,
                step=10.0,
                help="Wavelength for TPMS, Radius for Islands",
                key="run_feature_size",
            )
            diffusion_factor = diff_col.number_input(
                "Diffusion factor",
                value=saved.get("diffusion_factor", 0.0),
                min_value=0.0,
                max_value=2.0,
                step=0.1,
                format="%.2f",
                help="0.0 = Sharp interface. >0 = Mutual diffusion",
                key="run_diffusion_factor",
            )

        st.space("small")
        st.markdown("### :material/science: Solver and physics")
        with st.container(border=True):
            physics_mode = st.segmented_control(
                "Physics mode",
                ["thermal", "electrical", "mechanics", "permeability"],
                key="builder_physics_mode",
                on_change=on_builder_physics_mode_change,
            )
            solver = st.segmented_control(
                "Solver execution",
                ["skip", "chfem", "puma", "both"],
                key="builder_solver",
            )
            if not (physics_mode and solver and bg_type):
                st.info("Select a background, physics mode and solver.")
                st.stop()
            props = saved if saved.get("physics_mode") == physics_mode else {}
            st.markdown("**Material properties**")
            if physics_mode == "mechanics":
                p_a, p_b, p_pri, p_sec = (
                    "1.0 0.35",
                    "1.0 0.35",
                    "100.0 0.25",
                    "10.0 0.30",
                )
            elif physics_mode == "electrical":
                p_a, p_b, p_pri, p_sec = "1e-4", "1e-4", "1e-1", "1e-3"
            else:
                p_a, p_b, p_pri, p_sec = "0.3", "0.3", "30.0", "3.0"
            mat_col1, mat_col2 = st.columns(2)
            with mat_col1:
                prop_a = st.text_input("Prop A", props.get("prop_a", p_a), key="run_prop_a")
                prop_pri = st.text_input("Prop primary interface", props.get("prop_pri", p_pri), key="run_prop_pri")
            with mat_col2:
                prop_b = st.text_input("Prop B", props.get("prop_b", p_b), key="run_prop_b")
                prop_sec = st.text_input("Prop secondary interface", props.get("prop_sec", p_sec), key="run_prop_sec")
            void_phases_opt = ""
            if physics_mode == "permeability":
                void_phases_opt = st.text_input("Void phases", value=saved.get("void_phases_opt") or "0", key="run_void_phases_opt")
            st.text_input(
                "Default filler prop",
                key="builder_default_filler_prop",
                help=(
                    "Applied when a filler stage Parameters field does not "
                    "include prop=. Spaces are converted to underscores."
                ),
            )

        with st.expander("Advanced export and metrics", icon=":material/save:"):
            writers = ["vti", "zstd", "arrow"]
            fields = ["norm", "components", "both", "off"]
            writer_opt = st.selectbox(
                "Export format", writers, index=writers.index(saved.get("writer_opt", "vti")),
                key="run_writer_opt",
            )
            vti_fields_opt = st.selectbox(
                "Embed fields to VTI", fields, index=fields.index(saved.get("vti_fields_opt", "norm")),
                key="run_vti_fields_opt",
            )
            skip_structure_metrics = st.toggle(
                "Skip structure metrics", value=saved.get("skip_structure_metrics", False),
                key="run_skip_structure_metrics",
            )
            advanced_metrics = st.toggle(
                "Calculate advanced metrics", value=saved.get("advanced_metrics", False),
                key="run_advanced_metrics",
            )

        with st.expander("Deformation and microstructure", icon=":material/transform:"):
            poisson_ratio = st.number_input("Poisson ratio", value=saved.get("poisson_ratio", 0.4), step=0.1, key="run_poisson_ratio")
            stretch_axis = st.segmented_control(
                "Stretch axis",
                options=["X", "Y", "Z"],
                default=saved.get("stretch_axis", "X"),
                key="run_stretch_axis",
            )
            deformation_mode = st.radio(
                "Deformation mode",
                ["fine", "coarse"],
                index=['fine', 'coarse'].index(saved.get("deformation_mode", "fine")),
                horizontal=True,
                key="run_deformation_mode",
            )
            radius_col, contact_col = st.columns(2)
            tunnel_radius = radius_col.number_input(
                "Tunnel radius",
                value=saved.get("tunnel_radius", 3),
                step=1,
                min_value=1,
                key="run_tunnel_radius",
            )
            contact_radius = contact_col.number_input(
                "Contact radius",
                value=saved.get("contact_radius", 1),
                step=1,
                min_value=1,
                key="run_contact_radius",
            )
            fine_volume_tol = st.number_input(
                "Fine volume tolerance",
                value=saved.get("fine_volume_tol", 0.01),
                format="%.3f",
                key="run_fine_volume_tol",
            )
            fine_max_tilt_deg = st.number_input(
                "Fine max tilt (deg)",
                value=saved.get("fine_max_tilt_deg", 0.10),
                format="%.2f",
                key="run_fine_max_tilt_deg",
            )
            fine_ledger_cap = st.number_input(
                "Fine ledger cap",
                value=saved.get("fine_ledger_cap", 0.01),
                format="%.3f",
                key="run_fine_ledger_cap",
            )

        st.space("small")
        csv_file_path = st.text_input(
            "CSV log path",
            value=saved.get("csv_file_path", "comparison_results.csv"),
            icon=":material/description:",
            key="run_csv_file_path",
        )
        base_name = st.text_input(
            "Export basename",
            value=saved.get("base_name", "model"),
            icon=":material/drive_file_rename_outline:",
            key="run_base_name",
        )

        if not stretch_axis:
            st.info("Select a stretch axis.")
            st.stop()
        result_options = {
            "solver": solver, "prop_a": prop_a, "prop_b": prop_b,
            "prop_pri": prop_pri, "prop_sec": prop_sec, "writer_opt": writer_opt,
            "vti_fields_opt": vti_fields_opt, "skip_structure_metrics": skip_structure_metrics,
            "advanced_metrics": advanced_metrics,
        }
        cache_kwargs = {
            "voxel_size": float(voxel_size),
            "bg_type": bg_type,
            "phase_a_ratio": float(phase_a_ratio),
            "feature_size": float(feature_size),
            "diffusion_factor": float(diffusion_factor),
            "physics_mode": physics_mode,
            "void_phases_opt": void_phases_opt,
            "poisson_ratio": float(poisson_ratio),
            "deformation_mode": deformation_mode,
            "tunnel_radius": int(tunnel_radius),
            "contact_radius": int(contact_radius),
            "fine_volume_tol": float(fine_volume_tol),
            "fine_max_tilt_deg": float(fine_max_tilt_deg),
            "fine_ledger_cap": float(fine_ledger_cap),
        }

        settings = {
            **cache_kwargs, **result_options, "grid_size": grid_size, "base_rotation": base_rotation,
            "base_name": base_name, "stretch_axis": stretch_axis, "csv_file_path": csv_file_path,
            "default_prop": st.session_state.builder_default_filler_prop,
        }
        cache_kwargs["result_options"] = result_options
        if settings != saved:
            st.session_state._run_settings = settings
            q = st.session_state.recipe_queue
            if not q.empty:
                if any(saved.get(k) != v for k, v in settings.items() if k != "default_prop"):
                    q.loc[q.Status.isin([STATUS_COMPLETED, STATUS_EVICTED]), "Status"] = STATUS_PENDING
                    st.session_state.active_preview = None
                    st.session_state.execution_logs = {}
                save_persisted_queue(q)

        def _collect_protected_stems() -> list[str]:
            stems: list[str] = []
            rec_raw = st.session_state.get("active_recovered_raw")
            if rec_raw:
                stems.append(str(rec_raw))
            active_prev = st.session_state.get("active_preview")
            q_cur = st.session_state.get("recipe_queue")
            if active_prev and isinstance(q_cur, pd.DataFrame) and not q_cur.empty:
                for q_i, q_r in q_cur.iterrows():
                    lbl = format_step_label(
                        int(q_i),
                        str(q_r["Recipe"]),
                        _safe_float(q_r["Stretch"], 1.0),
                        _safe_int(q_r["Seed"], -1),
                    )
                    if lbl == active_prev:
                        stems.append(
                            build_step_cache_base(
                                base_name,
                                str(q_r["Recipe"]),
                                _safe_int(q_r["Seed"], -1),
                                int(grid_size),
                                int(base_rotation),
                                stretch_axis,
                                **cache_kwargs,
                            )
                        )
                        break
            return stems

        def _on_clear_preview_cache() -> None:
            st.session_state.active_preview = None
            st.session_state.active_recovered_raw = None
            q_cur = st.session_state.get("recipe_queue")
            if isinstance(q_cur, pd.DataFrame) and not q_cur.empty:
                q_cur = q_cur.copy()
                q_cur.loc[q_cur["Status"].isin([STATUS_COMPLETED, STATUS_EVICTED]), "Status"] = STATUS_PENDING
                st.session_state.recipe_queue = q_cur
                save_persisted_queue(q_cur)

        st.space("small")
        render_preview_cache_controls(
            on_clear_all=_on_clear_preview_cache,
            protected_stems=_collect_protected_stems(),
        )
        st.space("small")
        q = st.session_state.recipe_queue
        changed = False
        for idx, row in q[q.Status == STATUS_COMPLETED].iterrows():
            base = build_step_cache_base(
                base_name, str(row.Recipe), int(row.Seed), grid_size, base_rotation,
                stretch_axis, **cache_kwargs,
            )
            stem = f"{base}_L{stretch_token(row.Stretch)}"
            required = [".raw", ".nf", {"vti": ".vti", "zstd": ".pv", "arrow": ".arrow"}[writer_opt]]
            if physics_mode == "permeability":
                required.append(".phases.raw")
            if not all(resolve_project_path(stem + ext).is_file() for ext in required):
                q.at[idx, "Status"] = STATUS_EVICTED
                changed = True
        if changed:
            save_persisted_queue(q)
        if (q.Status == STATUS_EVICTED).any():
            st.caption("Evicted models are excluded from pending runs. Use Run selected step to rebuild.")
        render_output_downloads(csv_file_path)

    render_page_header()
    active_tab = st.segmented_control(
        "Navigation",
        [
            ":material/construction: 1. Recipe and sweep",
            ":material/visibility: 2. Execute and preview",
            ":material/dashboard: 3. Dashboard",
        ],
        default=":material/construction: 1. Recipe and sweep",
        label_visibility="collapsed",
    )

    if active_tab == ":material/construction: 1. Recipe and sweep":
        with st.container(border=True):
            with st.container(
                horizontal=True,
                horizontal_alignment="distribute",
                vertical_alignment="center",
            ):
                st.markdown("#### :material/tune: Configure sweep parameters")
                st.button(
                    "Add stage",
                    icon=":material/add:",
                    type="tertiary",
                    on_click=add_filler_stage,
                )

            st.caption(
                "Each filler stage is added to the same model. "
                "Volume-fraction sweeps are expanded as combinations; "
                "stretch and random seed are shared."
            )

            filler_options = list(DEFAULT_FILLER_PARAMS.keys())
            stage_ids = [int(value) for value in st.session_state.filler_stage_ids]
            for stage_number, stage_id in enumerate(stage_ids, start=1):
                with st.container(border=True):
                    with st.container(
                        horizontal=True,
                        horizontal_alignment="distribute",
                        vertical_alignment="center",
                    ):
                        st.markdown(f"**Filler stage {stage_number}**")
                        st.button(
                            "Remove",
                            key=f"remove_stage_{stage_id}",
                            icon=":material/close:",
                            type="tertiary",
                            width="content",
                            disabled=len(stage_ids) <= 1,
                            on_click=remove_filler_stage,
                            args=(stage_id,),
                        )

                    st.pills(
                        "Filler type",
                        filler_options,
                        key=stage_key(stage_id, "type"),
                        on_change=on_stage_filler_type_change,
                        args=(stage_id,),
                    )

                    filler_type = (
                        st.session_state.get(stage_key(stage_id, "type"))
                        or "rigidfiber"
                    )

                    input_col, reset_col = st.columns([6, 1])
                    input_col.text_input(
                        "Parameters",
                        key=stage_key(stage_id, "params"),
                        help=(
                            "Colon-separated key=value pairs. Supports mean_dir=X|Y|Z, "
                            "target_phase=A|B|any, attraction_retries=N, and prop=..."
                        ),
                    )
                    reset_col.button(
                        "Default",
                        key=f"reset_stage_params_{stage_id}",
                        icon=":material/undo:",
                        type="tertiary",
                        width="content",
                        on_click=reset_stage_params,
                        args=(stage_id,),
                        help="Reset this stage's filler parameters.",
                    )

                    suggestions = SUGGESTED_PARAMS_BY_TYPE.get(filler_type, ["prop"])
                    add_col, select_col = st.columns([1, 5])
                    add_col.button(
                        "+ Add key",
                        key=f"add_stage_param_{stage_id}",
                        type="secondary",
                        width="stretch",
                        help="Add the selected parameter key.",
                        on_click=add_selected_param,
                        args=(stage_id,),
                    )
                    selected_candidate = select_col.selectbox(
                        "Add parameter key",
                        suggestions,
                        index=None,
                        key=stage_key(stage_id, "param_candidate"),
                        placeholder="Choose a parameter to add",
                        label_visibility="collapsed",
                    )
                    if selected_candidate in get_existing_param_keys(
                        st.session_state.get(stage_key(stage_id, "params"), "")
                    ):
                        select_col.caption("This key is already included.")

                    st.markdown("**Volume fraction Vf**")
                    c1, c2, c3 = st.columns(3)
                    c1.number_input(
                        "Min",
                        step=0.01,
                        key=stage_key(stage_id, "vf_min"),
                        format="%.3f",
                    )
                    c2.number_input(
                        "Max",
                        step=0.01,
                        key=stage_key(stage_id, "vf_max"),
                        format="%.3f",
                    )
                    c3.number_input(
                        "Steps",
                        step=1,
                        min_value=1,
                        key=stage_key(stage_id, "vf_steps"),
                    )

            st.divider()
            stretch_col, seed_col = st.columns(2)
            with stretch_col:
                st.markdown("**Shared stretch ratio**")
                c4, c5, c6 = st.columns(3)
                c4.number_input(
                    "Min",
                    value=1.0,
                    step=0.1,
                    min_value=0.000001,
                    key="sweep_s_min",
                    format="%.2f",
                )
                c5.number_input(
                    "Max",
                    value=1.0,
                    step=0.1,
                    min_value=0.000001,
                    key="sweep_s_max",
                    format="%.2f",
                )
                c6.number_input(
                    "Steps",
                    value=1,
                    step=1,
                    min_value=1,
                    key="sweep_s_steps",
                )
            with seed_col:
                st.markdown("**Shared random seed**")
                c7, c8 = st.columns(2)
                c7.number_input(
                    "Start",
                    value=0,
                    step=1,
                    key="sweep_seed_start",
                    help="-1 uses random seeds",
                )
                c8.number_input(
                    "Count",
                    value=1,
                    step=1,
                    min_value=1,
                    key="sweep_seed_count",
                )

            with st.container(horizontal=True, horizontal_alignment="right"):
                st.button(
                    "Generate and append",
                    type="primary",
                    on_click=generate_and_add_sweep,
                    icon=":material/add_circle:",
                )
            if st.session_state.last_queue_message:
                st.info(st.session_state.last_queue_message, icon=":material/info:")

        st.space("small")
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.markdown("#### :material/format_list_bulleted: Simulation queue")
            st.button("Clear queue", icon=":material/delete_sweep:", on_click=clear_queue)

        queue_df = st.session_state.recipe_queue.copy()
        if queue_df.empty:
            st.info(
                "Add a sweep recipe or import an existing CSV log to create simulation steps. "
                "Previously generated models can still be opened from Tab 2 (Cached / Saved Models).",
                icon=":material/info:",
            )
        else:
            render_queue_metrics(queue_df)

        edited_queue = st.data_editor(
            queue_df,
            key=f"queue_editor_{st.session_state.get('queue_revision', 0)}",
            num_rows="dynamic",
            hide_index=True,
            disabled=["Status"],
            column_config={
                "Recipe": st.column_config.TextColumn(
                    "Microstructure recipe",
                    width="large",
                ),
                "Stretch": st.column_config.NumberColumn(
                    "Stretch",
                    format="%g",
                    min_value=0.000001,
                    width="small",
                ),
                "Seed": st.column_config.NumberColumn(
                    "Seed",
                    format="%d",
                    width="small",
                    help="-1 uses random seeds",
                ),
                "Status": st.column_config.TextColumn("Status", width="small"),
            },
            height=300,
        )
        if isinstance(edited_queue, pd.DataFrame) and not edited_queue.equals(queue_df):
            updated = edited_rows(queue_df, edited_queue)
            if not updated.astype(object).equals(queue_df.astype(object)):
                st.session_state.recipe_queue = updated
                st.session_state.active_preview = None
                st.session_state.execution_logs = {}
                save_persisted_queue(updated)
                st.session_state.queue_revision = st.session_state.get("queue_revision", 0) + 1
                st.rerun()

        st.space("small")
        io_col1, io_col2 = st.columns(2)
        with io_col1:
            with st.expander("Import queue from CSV", icon=":material/upload_file:"):
                import_mode = st.radio(
                    "Import mode",
                    ["Append", "Replace"],
                    horizontal=True,
                    key="queue_csv_import_mode",
                )
                uploaded_csv = st.file_uploader(
                    "Upload results CSV",
                    type=["csv"],
                    key="queue_csv_uploader",
                )
                csv_btn_col1, csv_btn_col2 = st.columns(2)
                if csv_btn_col1.button(
                    "Load from CSV log path",
                    icon=":material/folder_open:",
                    width="stretch",
                ):
                    target_csv = resolve_project_path(csv_file_path)
                    if not target_csv.exists():
                        st.error(f"CSV file not found: {csv_file_path}")
                    else:
                        imported = import_queue_rows_from_df(pd.read_csv(target_csv))
                        if imported.empty:
                            st.warning("No valid Recipe rows found in CSV.")
                        else:
                            if import_mode == "Replace":
                                st.session_state.recipe_queue = imported
                            else:
                                st.session_state.recipe_queue = pd.concat(
                                    [st.session_state.recipe_queue, imported],
                                    ignore_index=True,
                                )
                            save_persisted_queue(st.session_state.recipe_queue)
                            st.session_state.last_queue_message = (
                                f"Imported {len(imported)} step(s) from {csv_file_path}."
                            )
                            st.rerun()

                if csv_btn_col2.button(
                    "Load uploaded CSV",
                    icon=":material/publish:",
                    disabled=uploaded_csv is None,
                    width="stretch",
                ):
                    if uploaded_csv is not None:
                        imported = import_queue_rows_from_df(pd.read_csv(uploaded_csv))
                        if imported.empty:
                            st.warning("No valid Recipe rows found in uploaded CSV.")
                        else:
                            if import_mode == "Replace":
                                st.session_state.recipe_queue = imported
                            else:
                                st.session_state.recipe_queue = pd.concat(
                                    [st.session_state.recipe_queue, imported],
                                    ignore_index=True,
                                )
                            save_persisted_queue(st.session_state.recipe_queue)
                            st.session_state.last_queue_message = (
                                f"Imported {len(imported)} step(s) from {uploaded_csv.name}."
                            )
                            st.rerun()

        with io_col2:
            with st.expander(
                "Export batch Python script (.py)",
                icon=":material/code:",
            ):
                active_queue = st.session_state.recipe_queue
                grouped_preview = group_queue_rows(active_queue, only_pending=False)
                if not grouped_preview:
                    st.caption("Add at least one step to the queue to export a batch script.")
                else:
                    script_name = st.text_input(
                        "Script filename",
                        value=f"run_batch_{base_name}.py",
                        key="builder_batch_script_name",
                    )
                    batch_script_text = generate_batch_script(
                        active_queue,
                        grid_size=int(grid_size),
                        voxel_size=float(voxel_size),
                        bg_type=bg_type,
                        base_rotation=int(base_rotation),
                        phase_a_ratio=float(phase_a_ratio),
                        feature_size=float(feature_size),
                        diffusion_factor=float(diffusion_factor),
                        physics_mode=physics_mode,
                        solver=solver,
                        csv_file_path=csv_file_path,
                        base_name=base_name,
                        writer_opt=writer_opt,
                        vti_fields_opt=vti_fields_opt,
                        prop_a=prop_a,
                        prop_b=prop_b,
                        prop_pri=prop_pri,
                        prop_sec=prop_sec,
                        tunnel_radius=int(tunnel_radius),
                        contact_radius=int(contact_radius),
                        poisson_ratio=float(poisson_ratio),
                        stretch_axis=stretch_axis,
                        deformation_mode=deformation_mode,
                        fine_volume_tol=float(fine_volume_tol),
                        fine_max_tilt_deg=float(fine_max_tilt_deg),
                        fine_ledger_cap=float(fine_ledger_cap),
                        void_phases_opt=void_phases_opt,
                        skip_structure_metrics=bool(skip_structure_metrics),
                        advanced_metrics=bool(advanced_metrics),
                    )
                    st.caption(
                        f"Optimized into {len(grouped_preview)} grouped pipeline call(s) "
                        f"from {len(active_queue)} queue step(s)."
                    )
                    st.download_button(
                        "Download batch .py script",
                        data=batch_script_text.encode("utf-8"),
                        file_name=script_name if script_name.endswith(".py") else f"{script_name}.py",
                        mime="text/x-python",
                        icon=":material/download:",
                        type="primary",
                    )
                    if st.toggle("Preview generated script", value=False, key="preview_batch_py"):
                        st.code(batch_script_text, language="python")

    elif active_tab == ":material/visibility: 2. Execute and preview":
        has_queue = not st.session_state.recipe_queue.empty
        default_source = (
            ":material/play_circle: Queue & execute"
            if has_queue
            else ":material/history: Cached / saved models"
        )
        preview_source = (
            st.segmented_control(
                "Preview source",
                [
                    ":material/play_circle: Queue & execute",
                    ":material/history: Cached / saved models",
                ],
                default=default_source,
                key="builder_tab2_source",
            )
            or default_source
        )

        if preview_source == ":material/play_circle: Queue & execute":
            if st.session_state.recipe_queue.empty:
                st.info(
                    "Queue is empty. Add recipes in step 1, or switch to 'Cached / saved models' "
                    "to reopen previously generated models.",
                    icon=":material/info:",
                )
            else:
                with st.container(border=True):
                    st.markdown("### :material/play_circle: Pipeline execution control")
                    options = [
                        format_step_label(
                            int(idx),
                            str(row.Recipe),
                            _safe_float(row.Stretch, 1.0),
                            _safe_int(row.Seed, -1),
                        )
                        for idx, row in st.session_state.recipe_queue.iterrows()
                    ]
                    default_opt_idx = 0
                    if st.session_state.active_preview in options:
                        default_opt_idx = options.index(st.session_state.active_preview)
                    selected_label = st.selectbox(
                        "Target step", options, index=default_opt_idx
                    )
                    target_idx = options.index(selected_label)

                    @st.fragment
                    def execution_block() -> None:
                        progress_placeholder = st.empty()
                        queue_placeholder = st.empty()
                        log_placeholder = st.empty()
                        with st.container(horizontal=True):
                            if st.button(
                                "Stage preview",
                                type="secondary",
                                icon=":material/visibility:",
                            ):
                                st.session_state.active_preview = selected_label
                                st.rerun()

                            if st.button(
                                "Run selected step",
                                type="primary",
                                icon=":material/play_arrow:",
                            ):
                                row = st.session_state.recipe_queue.iloc[target_idx]
                                step_stretch = _safe_float(row["Stretch"], 1.0)
                                step_seed = _safe_int(row["Seed"], -1)
                                if step_seed < 0:
                                    step_seed = materialize_random_seed()
                                    st.session_state.recipe_queue.at[target_idx, "Seed"] = (
                                        step_seed
                                    )
                                ensure_project_dir(CACHE_DIR_NAME)
                                out_base = build_step_cache_base(
                                    base_name,
                                    str(row["Recipe"]),
                                    step_seed,
                                    int(grid_size),
                                    int(base_rotation),
                                    stretch_axis,
                                    **cache_kwargs,
                                )
                                enforce_preview_cache_limits(
                                    protected_stems=[*_collect_protected_stems(), out_base]
                                )
                                st.session_state.recipe_queue.at[target_idx, "Status"] = (
                                    STATUS_RUNNING
                                )
                                save_persisted_queue(st.session_state.recipe_queue)
                                queue_placeholder.dataframe(
                                    st.session_state.recipe_queue,
                                    hide_index=True,
                                )
                                with st.spinner("Running pipeline for selected step..."):
                                    res = run_cli_for_step(
                                        str(row["Recipe"]),
                                        step_stretch,
                                        step_seed,
                                        out_base,
                                        grid_size=int(grid_size),
                                        voxel_size=float(voxel_size),
                                        bg_type=bg_type,
                                        base_rotation=base_rotation,
                                        phase_a_ratio=float(phase_a_ratio),
                                        feature_size=float(feature_size),
                                        diffusion_factor=float(diffusion_factor),
                                        physics_mode=physics_mode,
                                        solver=solver,
                                        csv_file_path=csv_file_path,
                                        writer_opt=writer_opt,
                                        vti_fields_opt=vti_fields_opt,
                                        prop_a=prop_a,
                                        prop_b=prop_b,
                                        prop_pri=prop_pri,
                                        prop_sec=prop_sec,
                                        tunnel_radius=int(tunnel_radius),
                                        contact_radius=int(contact_radius),
                                        poisson_ratio=float(poisson_ratio),
                                        stretch_axis=stretch_axis,
                                        deformation_mode=deformation_mode,
                                        fine_volume_tol=float(fine_volume_tol),
                                        fine_max_tilt_deg=float(fine_max_tilt_deg),
                                        fine_ledger_cap=float(fine_ledger_cap),
                                        void_phases_opt=void_phases_opt,
                                        skip_structure_metrics=bool(skip_structure_metrics),
                                        advanced_metrics=bool(advanced_metrics),
                                    )
                                st.session_state.execution_logs[target_idx] = (
                                    clean_console_log(res.stdout)
                                )
                                st.session_state.recipe_queue.at[target_idx, "Status"] = (
                                    STATUS_COMPLETED
                                    if res.returncode == 0
                                    else STATUS_ERROR
                                )
                                save_persisted_queue(st.session_state.recipe_queue)
                                if res.returncode == 0:
                                    write_step_sidecar_metadata(
                                        out_base,
                                        [step_stretch],
                                        recipe=str(row["Recipe"]),
                                        seed=step_seed,
                                        bg_type=bg_type,
                                        physics_mode=physics_mode,
                                        solver=solver,
                                        base_name=base_name,
                                    )
                                    st.session_state.active_preview = format_step_label(
                                        int(target_idx),
                                        str(row["Recipe"]),
                                        step_stretch,
                                        step_seed,
                                    )
                                queue_placeholder.empty()
                                st.rerun()

                            if st.button(
                                "Run all pending steps",
                                type="secondary",
                                icon=":material/fast_forward:",
                            ):
                                grouped_pending = group_queue_rows(
                                    st.session_state.recipe_queue,
                                    only_pending=True,
                                )
                                total_groups = len(grouped_pending)
                                last_completed_idx: int | None = None
                                for g_num, group in enumerate(grouped_pending, start=1):
                                    indices = group["indices"]
                                    group_seed = int(group["seed"])
                                    if group_seed < 0:
                                        group_seed = materialize_random_seed()
                                        group["seed"] = group_seed
                                        for idx in indices:
                                            st.session_state.recipe_queue.at[idx, "Seed"] = (
                                                group_seed
                                            )
                                    for idx in indices:
                                        st.session_state.recipe_queue.at[idx, "Status"] = (
                                            STATUS_RUNNING
                                        )
                                    save_persisted_queue(st.session_state.recipe_queue)
                                    progress_placeholder.progress(
                                        (g_num - 1) / max(1, total_groups),
                                        text=(
                                            f"Running group {g_num}/{total_groups}: "
                                            f"{group['recipe']} (stretches={group['stretches']})"
                                        ),
                                    )
                                    queue_placeholder.dataframe(
                                        st.session_state.recipe_queue,
                                        hide_index=True,
                                    )
                                    ensure_project_dir(CACHE_DIR_NAME)
                                    out_base = build_step_cache_base(
                                        base_name,
                                        str(group["recipe"]),
                                        group_seed,
                                        int(grid_size),
                                        int(base_rotation),
                                        stretch_axis,
                                        **cache_kwargs,
                                    )
                                    enforce_preview_cache_limits(
                                        protected_stems=[*_collect_protected_stems(), out_base]
                                    )
                                    res = run_cli_for_step(
                                        str(group["recipe"]),
                                        group["stretches"],
                                        group_seed,
                                        out_base,
                                        grid_size=int(grid_size),
                                        voxel_size=float(voxel_size),
                                        bg_type=bg_type,
                                        base_rotation=base_rotation,
                                        phase_a_ratio=float(phase_a_ratio),
                                        feature_size=float(feature_size),
                                        diffusion_factor=float(diffusion_factor),
                                        physics_mode=physics_mode,
                                        solver=solver,
                                        csv_file_path=csv_file_path,
                                        writer_opt=writer_opt,
                                        vti_fields_opt=vti_fields_opt,
                                        prop_a=prop_a,
                                        prop_b=prop_b,
                                        prop_pri=prop_pri,
                                        prop_sec=prop_sec,
                                        tunnel_radius=int(tunnel_radius),
                                        contact_radius=int(contact_radius),
                                        poisson_ratio=float(poisson_ratio),
                                        stretch_axis=stretch_axis,
                                        deformation_mode=deformation_mode,
                                        fine_volume_tol=float(fine_volume_tol),
                                        fine_max_tilt_deg=float(fine_max_tilt_deg),
                                        fine_ledger_cap=float(fine_ledger_cap),
                                        void_phases_opt=void_phases_opt,
                                        skip_structure_metrics=bool(skip_structure_metrics),
                                        advanced_metrics=bool(advanced_metrics),
                                    )
                                    cleaned_log = clean_console_log(res.stdout)
                                    final_status = (
                                        STATUS_COMPLETED
                                        if res.returncode == 0
                                        else STATUS_ERROR
                                    )
                                    for idx in indices:
                                        st.session_state.execution_logs[idx] = cleaned_log
                                        st.session_state.recipe_queue.at[idx, "Status"] = (
                                            final_status
                                        )
                                    save_persisted_queue(st.session_state.recipe_queue)
                                    if res.returncode == 0:
                                        write_step_sidecar_metadata(
                                            out_base,
                                            group["stretches"],
                                            recipe=str(group["recipe"]),
                                            seed=int(group["seed"]),
                                            bg_type=bg_type,
                                            physics_mode=physics_mode,
                                            solver=solver,
                                            base_name=base_name,
                                        )
                                        last_completed_idx = int(indices[-1])
                                    else:
                                        break
                                if last_completed_idx is not None:
                                    last_row = st.session_state.recipe_queue.loc[
                                        last_completed_idx
                                    ]
                                    st.session_state.active_preview = format_step_label(
                                        int(last_completed_idx),
                                        str(last_row["Recipe"]),
                                        _safe_float(last_row["Stretch"], 1.0),
                                        _safe_int(last_row["Seed"], -1),
                                    )
                                progress_placeholder.empty()
                                queue_placeholder.empty()
                                st.rerun()

                            if target_idx in st.session_state.execution_logs:
                                st.button(
                                    "Clear logs",
                                    icon=":material/clear_all:",
                                    on_click=clear_log,
                                )

                        if target_idx in st.session_state.execution_logs:
                            with log_placeholder.expander(
                                f"Output log for step {target_idx}",
                                expanded=False,
                                icon=":material/terminal:",
                            ):
                                st.code(st.session_state.execution_logs[target_idx])

                    execution_block()

                st.space("medium")

                @st.fragment
                def preview_block() -> None:
                    if not st.session_state.active_preview:
                        return
                    try:
                        active_idx = options.index(st.session_state.active_preview)
                        row = st.session_state.recipe_queue.iloc[active_idx]
                    except ValueError:
                        st.warning("Selected preview step is no longer in the queue.")
                        return

                    stretch = _safe_float(row["Stretch"], 1.0)
                    step_seed = _safe_int(row["Seed"], -1)
                    ensure_project_dir(CACHE_DIR_NAME)
                    out_base = build_step_cache_base(
                        base_name,
                        str(row["Recipe"]),
                        step_seed,
                        int(grid_size),
                        int(base_rotation),
                        stretch_axis,
                        **cache_kwargs,
                    )
                    step_stem = f"{out_base}_L{stretch_token(stretch)}"
                    raw_path = resolve_project_path(f"{step_stem}.raw")
                    nf_path = resolve_project_path(f"{step_stem}.nf")

                    if nf_path.exists():
                        nz, ny, nx = read_grid_shape(str(nf_path), int(grid_size))
                    else:
                        lam_nu = stretch ** (-float(poisson_ratio))
                        if stretch_axis == "X":
                            nz = max(1, int(round(int(grid_size) * lam_nu)))
                            ny = max(1, int(round(int(grid_size) * lam_nu)))
                            nx = max(1, int(round(int(grid_size) * stretch)))
                        elif stretch_axis == "Y":
                            nz = max(1, int(round(int(grid_size) * lam_nu)))
                            ny = max(1, int(round(int(grid_size) * stretch)))
                            nx = max(1, int(round(int(grid_size) * lam_nu)))
                        else:
                            nz = max(1, int(round(int(grid_size) * stretch)))
                            ny = max(1, int(round(int(grid_size) * lam_nu)))
                            nx = max(1, int(round(int(grid_size) * lam_nu)))

                    render_model_viewer(
                        title_label=str(st.session_state.active_preview),
                        step_stem=step_stem,
                        base_stem=out_base,
                        raw_path=raw_path,
                        nz=nz,
                        ny=ny,
                        nx=nx,
                        csv_file_path=csv_file_path,
                        writer_opt=writer_opt,
                        widget_key_suffix="queue",
                    )

                preview_block()

        else:
            # --- Cached / Saved Models Browser (Crash Recovery & History) ---
            with st.container(border=True):
                st.markdown("### :material/history: Cached & saved models (Recovery)")
                st.caption(
                    "Browse previously generated .raw models on disk even after a browser crash, "
                    "page reload, or sidebar setting change."
                )
                dir_col, btn_col = st.columns([4, 1])
                scan_dir = dir_col.text_input(
                    "Model folder to scan",
                    value=CACHE_DIR_NAME,
                    key="builder_recovery_scan_dir",
                    help="Default is .gui_preview_cache, or enter any result folder (e.g. result_exp0_01).",
                )
                if btn_col.button(
                    "Refresh",
                    icon=":material/refresh:",
                    width="stretch",
                ):
                    st.rerun()

                cached_df = scan_cached_raw_models(scan_dir, csv_log_path=csv_file_path)
                if cached_df.empty:
                    st.info(
                        f"No generated .raw models found in `{scan_dir}`.",
                        icon=":material/info:",
                    )
                else:
                    display_cols = [
                        "Model",
                        "Grid",
                        "Mode",
                        "BG",
                        "Stretch",
                        "Size",
                        "Updated",
                        "Recipe",
                    ]
                    st.dataframe(
                        cached_df[display_cols],
                        hide_index=True,
                        height=220,
                    )
                    model_labels = [
                        f"{r['Raw Path']} ({r['Grid']}, {r['Updated']})"
                        + (f" — {r['Recipe']}" if r["Recipe"] else "")
                        for _, r in cached_df.iterrows()
                    ]
                    default_rec_idx = 0
                    if st.session_state.active_recovered_raw in cached_df["Raw Path"].tolist():
                        default_rec_idx = cached_df["Raw Path"].tolist().index(
                            st.session_state.active_recovered_raw
                        )
                    sel_rec_label = st.selectbox(
                        "Select cached model to inspect or export",
                        model_labels,
                        index=default_rec_idx,
                        key="builder_recovery_select",
                    )
                    rec_idx = model_labels.index(sel_rec_label)
                    rec_row = cached_df.iloc[rec_idx]

                    act_c1, act_c2 = st.columns([1, 1])
                    if act_c1.button(
                        "Open 3D / 2D preview",
                        type="primary",
                        icon=":material/visibility:",
                        width="stretch",
                    ):
                        st.session_state.active_recovered_raw = str(rec_row["Raw Path"])
                        st.rerun()

                    has_recipe = bool(str(rec_row["Recipe"]).strip())
                    if act_c2.button(
                        "Restore recipe to queue",
                        type="secondary",
                        icon=":material/add_to_queue:",
                        disabled=not has_recipe,
                        width="stretch",
                    ):
                        new_row = pd.DataFrame(
                            [
                                {
                                    "Recipe": str(rec_row["Recipe"]),
                                    "Stretch": _safe_float(rec_row["Stretch"], 1.0),
                                    "Seed": _safe_int(rec_row["Seed"], -1),
                                    "Status": STATUS_PENDING,
                                }
                            ],
                            columns=QUEUE_COLUMNS,
                        )
                        st.session_state.recipe_queue = pd.concat(
                            [st.session_state.recipe_queue, new_row],
                            ignore_index=True,
                        )
                        assign_queue_seeds(st.session_state.recipe_queue)
                        save_persisted_queue(st.session_state.recipe_queue)
                        st.success("Restored step to the simulation queue.")

            if st.session_state.active_recovered_raw and not cached_df.empty:
                matched_rec = cached_df[
                    cached_df["Raw Path"] == st.session_state.active_recovered_raw
                ]
                if not matched_rec.empty:
                    r_item = matched_rec.iloc[0]
                    st.space("medium")

                    @st.fragment
                    def recovered_preview_block() -> None:
                        render_model_viewer(
                            title_label=f"{r_item['Model']} ({r_item['Grid']})",
                            step_stem=str(r_item["Step Stem"]),
                            base_stem=str(r_item["Base Stem"]),
                            raw_path=Path(str(r_item["Raw Path"])),
                            nz=int(r_item["NZ"]),
                            ny=int(r_item["NY"]),
                            nx=int(r_item["NX"]),
                            csv_file_path=csv_file_path,
                            writer_opt=writer_opt,
                            widget_key_suffix="recovered",
                        )

                    recovered_preview_block()

    elif active_tab == ":material/dashboard: 3. Dashboard":
        html_out = csv_file_path.replace(".csv", ".html")
        with st.container(border=True):
            st.markdown("### :material/insert_chart: Results dashboard")
            st.caption("Inspect the CSV log and build a standalone HTML report.")
            if st.button(
                "Generate or refresh HTML report",
                type="primary",
                icon=":material/refresh:",
            ):
                if resolve_project_path(csv_file_path).exists():
                    with st.spinner("Rendering HTML report components..."):
                        res = run_project_command(
                            [
                                sys.executable,
                                "render_results_dashboard.py",
                                "--csv",
                                csv_file_path,
                            ]
                        )
                    if res.returncode == 0:
                        st.success(
                            "Dashboard static build complete.",
                            icon=":material/check_circle:",
                        )
                    else:
                        st.error("Dashboard renderer failed.", icon=":material/error:")
                    with st.expander(
                        "Renderer output log",
                        icon=":material/terminal:",
                    ):
                        st.code(clean_console_log(res.stdout))
                else:
                    st.error("Target CSV log file not found.")

        st.space("small")
        with st.container(border=True):
            render_csv_dashboard(csv_file_path, html_out=html_out)


def main() -> None:
    st.set_page_config(
        page_title="microsimflow Builder",
        page_icon=":material/hive:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_builder()


if __name__ == "__main__":
    main()
