"""Shared helpers for Exp11--14. No changes to production micro_builder code."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

# Support `python exp/run_exp*.py` from the repository root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def new_result_dir(exp, output_dir=None):
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=False)
        return path
    for i in range(1, 10000):
        path = Path(f"result_exp{exp}_{i:02d}")
        if not path.exists():
            path.mkdir()
            return path
    raise RuntimeError("No free result directory")


def save_config(out, args, **extra):
    (out / "config.json").write_text(
        json.dumps({**vars(args), **extra}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def metric_row(grid):
    from micro_builder import compute_structure_metrics

    m = compute_structure_metrics(grid)
    return {
        "Filler_Frac": float(np.mean(grid >= 4)),
        "Primary_Inter_Frac": float(np.mean(grid == 3)),
        "Secondary_Inter_Frac": float(np.mean(grid == 2)),
        **m,
    }


def phase_plot(ax, grid, axis=0, index=None):
    from matplotlib.colors import ListedColormap, BoundaryNorm

    if index is None:
        index = grid.shape[axis] // 2
    cmap = ListedColormap(["#eceef2", "#c2c6ce", "#e2bc64", "#df774f", "#355e86"])
    norm = BoundaryNorm(np.arange(-0.5, 5.5), cmap.N)
    im = ax.imshow(np.minimum(np.take(grid, index, axis=axis), 4),
                   cmap=cmap, norm=norm, interpolation="nearest", origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def phase_legend(fig):
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(facecolor=c, label=n) for n, c in [
        ("Matrix", "#eceef2"), ("Secondary", "#e2bc64"),
        ("Primary", "#df774f"), ("Filler", "#355e86")]],
        loc="lower center", ncol=4, frameon=False)


def local_offsets(mask, r_thin, r_thick, origin=None):
    """Exact discrete Euclidean dilation, including core, as in RSA shell extraction.

    EDT <= integer radius equals dilation by the spherical voxel footprint.
    Origin is the stamp's integer center, expressed in ZYX coordinates.
    """
    if not 1 <= r_thin <= r_thick:
        raise ValueError("Require 1 <= r_thin <= r_thick")
    mask = np.asarray(mask, dtype=bool)
    center = np.array(mask.shape) // 2 if origin is None else np.asarray(origin)
    core = np.argwhere(mask) - center
    padded = np.pad(mask, r_thick, mode="constant")
    distance = distance_transform_edt(~padded)
    pc = center + r_thick
    thin = np.argwhere(distance <= r_thin) - pc
    thick = np.argwhere(distance <= r_thick) - pc
    return core, thin, thick


def paste_stamp(comp, shell, center_zyx, offsets, filler_id=4):
    """Use the production overlap writer and saturating shell counters."""
    from micro_builder.fill_deform import _add_shell_safely, _write_candidate_fast

    center = np.asarray(center_zyx, dtype=np.int64)
    core, thin, thick = offsets
    _write_candidate_fast(comp, shell, *map(int, center), core,
                          np.full(len(core), filler_id, dtype=np.uint8))
    for points, kwargs in ((thin, {"add_thin": 1}), (thick, {"add_thick": 1})):
        z, y, x = ((points + center) % np.array(comp.shape)).T
        _add_shell_safely(shell, z, y, x, **kwargs)


def sphere_at(center, radius):
    """Sample one continuous sphere at integer lattice points, with fractional center."""
    center = np.asarray(center, dtype=float)
    anchor = np.floor(center).astype(int)
    half = int(np.ceil(radius)) + 1
    z, y, x = np.ogrid[-half:half+1, -half:half+1, -half:half+1]
    frac = center - anchor
    mask = ((z-frac[0])**2 + (y-frac[1])**2 + (x-frac[2])**2 <= radius**2)
    return anchor, mask
