# Builder and pipeline validation

Use a disposable checkout or working directory for these checks. The app shares queue state across sessions in the same checkout. Use a fresh CSV for each test series. Record the commit, Python environment, solver versions, GPU and browser with the results.

## 1. Automated regression tests

From the repository root, run

```bash
python -m unittest discover -s tests -v
```

The suite generates small models, exercises Streamlit with AppTest and checks successful, failed and missing solver log output with substitute commands. A passing suite leaves real solver accuracy, GPU rendering and browser downloads to the checks below.

## 2. Placement reuse and recovery

Start with the [first model](BUILDER.md#first-model). Set stretch Min to `1.00`, Max to `1.02`, Steps to `6` and seed Start to `-1`. Use one seed and select **skip**. Keep only these six rows in the test queue.

- [ ] After **Generate and append**, all six rows show the same nonnegative seed. Record it.
- [ ] Run the first row with **Run selected step**. Close the session after completion. Reopen Builder and verify the grid size, background, physics, solver, CSV path, seed and first row status.
- [ ] Run the remaining rows with **Run all pending steps**. The five remaining stretches form one group. Expect six distinct CSV basenames ending in `_L1.00`, `_L1.004`, `_L1.008`, `_L1.012`, `_L1.016`, `_L1.02`. The small grid can produce identical dimensions at adjacent ratios.
- [ ] Save the CSV and export the batch script. Verify one task with six stretches and the recorded seed. Use a different CSV path if executing the script separately.
- [ ] Change one row's seed. Only that row should become Pending. Change **Prop A** and check that the other completed rows return to Pending.
- [ ] Import the original CSV using **Replace**. Confirm the original seeds and six Pending rows. Check sidebar settings separately.

## 3. Model identity and downloads

- [ ] Open a model containing two filler types. Choose a noncentral Y slice, download the PNG and compare the orientation and colors. Repeat with synchronization disabled. The ZIP thumbnail remains the central Z slice.
- [ ] Rotate the WebGL2 model, snap an axis, hide a phase and adjust clipping. Open the exported HTML in a WebGL2 browser with the network disconnected. Check that the grid and controls load.
- [ ] With a model containing only IDs 0–15, expect no phase-limit warning. If a grid containing ID 16 is available, expect a warning in WebGL2 and standalone HTML. Inspect ID 16 in the 2D view.
- [ ] Open two results with identical filenames in different folders and distinct CSV values. Verify that each preview shows its own values. A third, unmatched path should have no solver value.
- [ ] In a disposable cache, move one completed step's RAW outside the cache. Reload Builder. The step should become Evicted and stay out of pending runs. Rebuild it with **Run selected step**.

## 4. Permeability without a solver

Run in the repository root with unused output names.

```bash
python run_pipeline.py --size 32 --bg_type lamellar --seed 42 \
  --physics_mode permeability --void_phases 0 --solver skip \
  --recipe "sphere:0.05:radius=1:target_phase=B" \
  --basename check_perm --csv_log check_perm.csv
python run_recalc.py --csv_log check_perm.csv --solver skip
```

The recalculation creates `check_perm.csv.backup`. Check both grids and the CSV with the following command.

```bash
python - <<'PY'
import csv
import numpy as np

def first(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return next(csv.DictReader(stream))

row = first("check_perm.csv")
old = first("check_perm.csv.backup")
base = row["Basename"]
mask = np.fromfile(base + ".raw", dtype=np.uint8)
phases = np.fromfile(base + ".phases.raw", dtype=np.uint8)
assert mask.size == phases.size == 32**3
assert np.array_equal(mask, phases == 0)
assert int(row["N_Filler_Voxels"]) == np.count_nonzero(phases >= 4) > 0
assert row["Seed"] == "42"
assert row["N_Filler_Voxels"] == old["N_Filler_Voxels"]
print("Verified", base, row["N_Filler_Voxels"], "filler voxels")
PY
```

## 5. Real solver checks

Use a working GPU environment for chfem and an installed PuMA backend. Start with a single electrical model.

```bash
python run_pipeline.py --size 32 --bg_type single --seed 42 \
  --physics_mode electrical --solver both --vti_fields norm \
  --recipe "sphere:0.05:radius=1:prop=1e4" \
  --basename check_elec --csv_log check_elec.csv
python run_recalc.py --csv_log check_elec.csv --solver both
```

- [ ] Compare each backend's finite Txx, Tyy and Tzz with its own values in the backup. Check solver convergence messages and timings. A valid tensor alone does not establish convergence or agreement between discretizations.
- [ ] Inspect the VTI in ParaView. If chfem produced the corresponding binaries, look for `Potential_X` and `Electric_Current_X_Norm`.
- [ ] For a failure test, use a separate disposable environment with chfem unavailable. Keep a previous metrics log. A requested chfem run should fail and Builder should show Error. A failed recalculation can leave previous CSV results visible.
- [ ] If testing mechanics, check all six diagonal stiffness entries. For permeability use a known connected void network and verify the void mask before comparing backends.

Record unexpected behavior with the CSV row, build log, solver log and exact command or batch script. Preserve the model before cache cleanup.
