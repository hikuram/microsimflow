"""Exp11: deterministic verification of interface construction and PBC."""
import argparse
import numpy as np

from verification_utils import (new_result_dir, save_config, append_csv,
    local_offsets, paste_stamp, metric_row, phase_plot, phase_legend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--tunnel-radius", type=int, default=3)
    parser.add_argument("--contact-radius", type=int, default=1)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    from micro_builder import get_sphere_mask, finalize_microstructure, label_pbc_6n_fast
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n, r, rt = args.size, args.radius, args.tunnel_radius
    rn = max(1, rt - 1)  # current production rule
    if n <= 4*r + 4*rt + 4:
        parser.error("Size is too small for isolated spheres and their periodic images")
    out = new_result_dir(11, args.output_dir)
    save_config(out, args, thin_radius=rn, coordinate_order="ZYX")
    mid = n // 2
    center = np.array([mid]*3)
    # gap = distance of continuous sphere surfaces along X; the raster may differ.
    gaps = {"isolated_pair": 2*rt+2, "near_secondary": rn+rt,
            "near_primary": 2*rn-1, "face_touch": 1,
            "tangent": 0, "overlap": -max(1, r//2)}
    cases = {"single": ([center], r)}
    for name, gap in gaps.items():
        d = 2*r + gap
        a = center - np.array([0,0,d//2])
        b = a + np.array([0,0,d])
        cases[name] = ([a,b],r)
    cases.update({"voxel_face": ([center, center+[0,0,1]], 0),
                  "voxel_edge": ([center, center+[0,1,1]], 0),
                  "voxel_corner": ([center, center+[1,1,1]], 0)})
    shifts = {"interior": np.array([0,0,0]),
              "x_boundary": np.array([0,0,-mid-1]),
              "corner_boundary": np.array([-mid-1,-mid-1,-mid-1])}
    figure_cases = ["single", *gaps]
    fig, axs = plt.subplots(2, len(figure_cases), figsize=(2.2*len(figure_cases), 5), squeeze=False)
    failures = 0
    for case, (centers, radius) in cases.items():
        mask = np.ones((1,1,1), dtype=bool) if radius == 0 else get_sphere_mask(radius)[0]
        offsets = local_offsets(mask, rn, rt)
        for mode_i, mode in enumerate(("electrical", "thermal")):
            ref = None
            for name, shift in shifts.items():
                comp = np.zeros((n,n,n), dtype=np.uint8)
                shell = np.zeros_like(comp)
                bg = np.zeros_like(comp)
                for c in centers:
                    paste_stamp(comp, shell, (c+shift) % n, offsets)
                grid = finalize_microstructure(comp, bg, shell, physics_mode=mode,
                                               contact_radius=args.contact_radius)
                if ref is None:
                    ref = (comp.copy(), shell.copy(), grid.copy())
                expected = [np.roll(a, tuple(shift), axis=(0,1,2)) for a in ref]
                diffs = [int(np.count_nonzero(a != b)) for a,b in zip((comp,shell,grid), expected)]
                clusters, largest = label_pbc_6n_fast(comp >= 4)
                expected_clusters = {"single":1, "isolated_pair":2, "voxel_face":1,
                                     "voxel_edge":2, "voxel_corner":2}.get(case)
                # Only assert unambiguous properties. Near-contact counts are observations.
                isolation_ok = (not np.any((grid==2)|(grid==3))) if case in ("single","isolated_pair") else True
                passed = not any(diffs) and isolation_ok and (expected_clusters is None or clusters == expected_clusters)
                failures += int(not passed)
                row = {"Case":case, "Mode":mode, "Location":name,
                       "Radius_vox":radius, "Surface_gap_vox":gaps.get(case,""),
                       "Core_overlap_voxels":int(np.count_nonzero(shell & 128)),
                       "Raw_thin_ge2_outside_core":int(np.count_nonzero(((shell & 127)//16 >= 2) & (comp<4))),
                       "Raw_secondary_candidate_voxels":int(np.count_nonzero((((shell & 127)//16)==1) & ((shell & 15)>=2) & (comp<4))),
                       "Core_clusters_6n":int(clusters), "Core_largest_6n":int(largest),
                       "Expected_core_clusters":expected_clusters if expected_clusters is not None else "",
                       "Comp_PBC_mismatch":diffs[0], "Shell_PBC_mismatch":diffs[1], "Final_PBC_mismatch":diffs[2],
                       "Isolation_OK":isolation_ok, "Verdict":"PASS" if passed else "FAIL", **metric_row(grid)}
                append_csv(out / "exp11_interface_pbc_results.csv", row)
                np.savez_compressed(out / f"{case}_{mode}_{name}.npz", comp=comp, shell=shell, phase=grid)
                if case in figure_cases and name == "interior":
                    ax = axs[mode_i, figure_cases.index(case)]
                    phase_plot(ax, grid)
                    ax.set_title(f"{case}\n{mode}", fontsize=9)
    phase_legend(fig)
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(out / "exp11_interface_montage.png", dpi=180)
    plt.close(fig)

    # Fabricated counters test cleanup directly: one isolated candidate and one
    # one-voxel bridge anchored by two face-adjacent filler voxels.
    for name, shift in shifts.items():
        comp = np.zeros((n,n,n), dtype=np.uint8)
        shell = np.zeros_like(comp)
        bridge = (center+shift) % n
        island = (center + [0,5,0] + shift) % n
        for delta in ([0,0,-1], [0,0,1]):
            comp[tuple((bridge+delta)%n)] = 4
        shell[tuple(bridge)] = 2*16+2
        shell[tuple(island)] = 2*16+2
        grid = finalize_microstructure(comp, np.zeros_like(comp), shell,
                                       physics_mode="electrical", contact_radius=args.contact_radius)
        ok = grid[tuple(bridge)] == 3 and grid[tuple(island)] == 0
        failures += int(not ok)
        append_csv(out/"exp11_cleanup_results.csv", {"Location":name,
                   "Bridge_ID":int(grid[tuple(bridge)]), "Isolated_ID":int(grid[tuple(island)]),
                   "Verdict":"PASS" if ok else "FAIL"})
    print(f"Exp11 finished: {out} (failed checks: {failures})")
    if failures:
        print("Inspect FAIL rows; the script does not repair production behavior.")

if __name__ == "__main__":
    main()
