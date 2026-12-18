#!/usr/bin/env python3
"""
Microsimflow Utility: Standalone Recalculation Pipeline
Executes solvers on existing .raw models with optional property overrides.
Recalculates structure descriptors and updates the CSV result log in-place.
"""

import argparse
import csv
import os
import shutil
import subprocess
import numpy as np

from micro_builder import compute_structure_metrics, export_chfem_inputs
from micro_builder.postprocess import compute_advanced_metrics
from pipeline.io_csv import (
    ensure_structure_metric_columns,
    parse_chfem_log,
    parse_nf_properties,
    structure_metrics_to_csv_fields,
)
from pipeline.solver_puma import (
    run_puma_elasticity,
    run_puma_laplace,
    run_puma_permeability,
)


def get_fallback_props(mode):
    """Return default fallback material properties for the given physics mode."""
    if mode == "thermal":
        return {0: "0.3", 1: "0.3", 2: "3.0", 3: "30.0", 4: "300.0"}
    elif mode == "electrical":
        return {0: "1e-4", 1: "1e-4", 2: "1e-3", 3: "1e-1", 4: "1e4"}
    elif mode == "permeability":
        return {0: "0.0", 1: "1.0"}
    else:  # mechanics
        return {
            0: "1.0 0.35",
            1: "1.0 0.35",
            2: "10.0 0.30",
            3: "100.0 0.25",
            4: "1000.0 0.20",
        }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recalculate solvers and metrics for existing Microsimflow models."
    )
    parser.add_argument("--csv_log", required=True, help="Target CSV log to process")
    parser.add_argument(
        "--solver", choices=["chfem", "puma", "both", "skip"], default="chfem"
    )
    parser.add_argument(
        "--physics_mode",
        choices=["thermal", "electrical", "mechanics", "permeability"],
        default="thermal",
    )
    parser.add_argument(
        "--void_phases",
        type=int,
        nargs="+",
        default=[0],
        help="Phase IDs to be treated as void in permeability mode.",
    )
    parser.add_argument(
        "--overwrite_props",
        action="store_true",
        help="Ignore old .nf properties and use CLI defaults",
    )
    parser.add_argument(
        "--advanced_metrics",
        action="store_true",
        help="Recalculate advanced PoreSpy metrics",
    )
    parser.add_argument(
        "--pbc_pad",
        type=int,
        default=20,
        help="Padding voxels for PBC-aware morphology metrics",
    )
    parser.add_argument(
        "--prop_A", type=str, default=None, help="Property value for Polymer A (Phase 0)."
    )
    parser.add_argument(
        "--prop_B", type=str, default=None, help="Property value for Polymer B (Phase 1)."
    )
    parser.add_argument(
        "--prop_inter2",
        type=str,
        default=None,
        help="Property value for Secondary Contact (Phase 2).",
    )
    parser.add_argument(
        "--prop_inter",
        type=str,
        default=None,
        help="Property value for Primary Contact (Phase 3).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.csv_log):
        print(f"Error: CSV file '{args.csv_log}' not found.")
        return

    # 1. Create a backup of the original CSV
    backup_path = args.csv_log + ".backup"
    shutil.copy2(args.csv_log, backup_path)
    print("--- Recalculation Mode Started ---")
    print(f"Backup created at: {backup_path}")

    with open(args.csv_log, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    # Ensure metric columns exist in header
    header, rows = ensure_structure_metric_columns(header, rows)

    try:
        idx_basename = header.index("Basename")
        idx_grid_size = header.index("Grid_Size")
        idx_voxel_size = header.index("Voxel_Size_m")
        # Default to args.physics_mode if Mode column doesn't exist
        idx_mode = header.index("Mode") if "Mode" in header else -1
    except ValueError as e:
        print(f"Error: CSV is missing required columns ({e})")
        return

    # 2. Iterate through each model in the CSV
    for row_idx, row in enumerate(rows):
        basename = row[idx_basename]
        grid_size_str = row[idx_grid_size]
        voxel_size = float(row[idx_voxel_size])
        mode = row[idx_mode] if idx_mode >= 0 and row[idx_mode] else args.physics_mode
        fallback_props = get_fallback_props(mode)

        print(f"\nRecalculating: {basename} (mode={mode})")

        raw_file = f"{basename}.raw"
        nf_file = f"{basename}.nf"

        if not os.path.exists(raw_file):
            print(f"  Skipping: {raw_file} not found.")
            continue

        # Restore grid to determine unique Phase IDs
        dim_parts = grid_size_str.split("x")
        nx, ny, nz = int(dim_parts[0]), int(dim_parts[1]), int(dim_parts[2])
        final_grid = np.fromfile(raw_file, dtype=np.uint8).reshape((nz, ny, nx))

        # 3. Resolve Property Map
        prop_map = parse_nf_properties(nf_file)
        export_grid = final_grid
        chfem_base = basename
        cleanup_temp_chfem = False

        if mode == "permeability":
            unique_vals = set(np.unique(final_grid).astype(int).tolist())
            if unique_vals.issubset({0, 1}) and not args.overwrite_props:
                export_grid = final_grid
            else:
                export_grid = np.zeros_like(final_grid)
                for vp in args.void_phases:
                    export_grid[final_grid == vp] = 1
                chfem_base = f"{basename}_recalc_perm_tmp"
                cleanup_temp_chfem = True
            export_prop_map = {0: "0.0", 1: "1.0"}
            if args.solver in ["chfem", "both"] and (
                cleanup_temp_chfem or args.overwrite_props or not os.path.exists(nf_file)
            ):
                export_chfem_inputs(
                    export_grid, chfem_base, voxel_size, mode, export_prop_map
                )
        else:
            if args.overwrite_props or not prop_map:
                print("  Updating properties from command-line arguments...")
                cli_overrides = {
                    0: args.prop_A,
                    1: args.prop_B,
                    2: args.prop_inter2,
                    3: args.prop_inter,
                }
                unique_ids = np.unique(final_grid)

                for uid in unique_ids:
                    uid_int = int(uid)
                    # Priority 1: User-specified CLI override
                    if uid_int in cli_overrides and cli_overrides[uid_int] is not None:
                        prop_map[uid_int] = cli_overrides[uid_int]
                    # Priority 2: Keep existing .nf property if present (protects multiple filler IDs)
                    elif uid_int in prop_map:
                        continue
                    # Priority 3: Hard fallback for missing data
                    else:
                        if uid_int in fallback_props:
                            prop_map[uid_int] = fallback_props[uid_int]
                        elif uid_int >= 4:
                            prop_map[uid_int] = fallback_props[4]

                # Re-export .nf for chfem with corrected properties
                export_chfem_inputs(final_grid, basename, voxel_size, mode, prop_map)
            elif args.solver in ["chfem", "both"] and not os.path.exists(nf_file):
                export_chfem_inputs(final_grid, basename, voxel_size, mode, prop_map)

        # 4. Compute structure metrics directly from final_grid
        print("  Computing structure metrics...")
        structure_metrics = compute_structure_metrics(final_grid)

        # Calculate advanced PoreSpy metrics if requested
        if args.advanced_metrics:
            adv_metrics = compute_advanced_metrics(
                final_grid, voxel_size, filler_start_id=4, pbc_pad=args.pbc_pad
            )
            structure_metrics.update(adv_metrics)

        metric_fields = structure_metrics_to_csv_fields(structure_metrics)

        # Update the row with new metrics safely
        for col_name, value in metric_fields.items():
            if col_name in header:
                row[header.index(col_name)] = value

        # 5. Execute Solvers
        comp_suffixes = ["xx", "yy", "zz", "yz", "zx", "xy"]

        if args.solver in ["chfem", "both"]:
            print(f"  Running chfem ({mode})...")
            log_file = f"{basename}_metrics.txt"
            chfem_cmd = [
                "chfem_exec",
                f"{chfem_base}.nf",
                f"{chfem_base}.raw",
                "-m",
                log_file,
            ]
            try:
                subprocess.run(chfem_cmd)
                res_diag, ctime = parse_chfem_log(log_file)
                if res_diag[0] != "":
                    if "chfem_Time_s" in header:
                        row[header.index("chfem_Time_s")] = f"{ctime:.2f}"
                    for i, suffix in enumerate(comp_suffixes):
                        col_c = f"chfem_T{suffix}"
                        if col_c in header:
                            row[header.index(col_c)] = res_diag[i]
            finally:
                if cleanup_temp_chfem:
                    for ext in (".raw", ".nf"):
                        tmp_path = f"{chfem_base}{ext}"
                        if os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass

        if args.solver in ["puma", "both"]:
            print(f"  Running puma ({mode})...")
            if mode == "mechanics":
                puma_results, ptime = run_puma_elasticity(
                    final_grid, voxel_size, prop_map
                )
                if puma_results[0] is not None:
                    if "puma_Time_s" in header:
                        row[header.index("puma_Time_s")] = f"{ptime:.2f}"
                    for i, suffix in enumerate(comp_suffixes):
                        col_p = f"puma_T{suffix}"
                        if col_p in header:
                            row[header.index(col_p)] = puma_results[i]

            elif mode == "permeability":
                puma_results, ptime = run_puma_permeability(
                    export_grid, voxel_size, solid_cutoff=(0, 0)
                )
                if puma_results[0] is not None:
                    if "puma_Time_s" in header:
                        row[header.index("puma_Time_s")] = f"{ptime:.2f}"
                    for i, suffix in enumerate(comp_suffixes):
                        col_p = f"puma_T{suffix}"
                        if col_p in header:
                            row[header.index(col_p)] = puma_results[i]

            else:
                cond_map = {k: float(v.split()[0]) for k, v in prop_map.items()}
                pkx, pky, pkz, ptime = run_puma_laplace(
                    final_grid, voxel_size, mode, cond_map
                )
                if pkx is not None:
                    if "puma_Time_s" in header:
                        row[header.index("puma_Time_s")] = f"{ptime:.2f}"
                    puma_results = [pkx, pky, pkz, "", "", ""]
                    for i, suffix in enumerate(comp_suffixes):
                        col_p = f"puma_T{suffix}"
                        if col_p in header:
                            row[header.index(col_p)] = puma_results[i]

        rows[row_idx] = row

        # 6. Incremental save
        with open(args.csv_log, mode="w", newline="", encoding="utf-8") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(header)
            writer.writerows(rows)
            out_f.flush()
            os.fsync(out_f.fileno())

    print(f"\n--- Recalculation Complete. Saved to {args.csv_log} ---")


if __name__ == "__main__":
    main()
