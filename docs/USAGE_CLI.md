# CLI Usage & Custom Pipelines

This document explains how to use the Microsimflow pipeline to design custom simulations, import real experimental images, and manage recalculations.

## 1. Running Custom Pipelines (Digital Generation)

You can easily design and run a custom simulation by passing arguments directly to `run_pipeline.py`. Use `python3 run_pipeline.py --help` to see all available parameters.

Run from the project root. The [README example](../README.md#command-line) uses a fixed seed and bypasses both solvers. CLI defaults include a 200³ gyroid, thermal physics and both solvers. Specify these options explicitly when comparing with Builder.

| Option | Effect |
| --- | --- |
| `--solver skip` | Generate geometry, exports and structure descriptors without running the solvers. Other choices are `chfem`, `puma` and `both`. |
| `--seed 42` | Fix the random generator. If omitted or negative, a concrete seed is generated and recorded in the CSV. |
| `--stretch_ratios 1 1.004 1.2` | Reuse one placement. Output suffixes are `_L1.00`, `_L1.004` and `_L1.20`. Each ratio acts on the original model. |
| `--stretch_axis X` | Choose X, Y or Z. The default Poisson ratio is 0.4. Choose `--deformation_mode fine` (default) or `coarse`. |
| `--writer vti` | Write ParaView data. Other writer choices are `zstd` and `arrow` with their respective dependencies. |
| `--vti_fields norm` | Select `norm` (default), `components`, `both` or `off` for additional chfem fields. See [output formats](OUTPUT_DATA_FORMAT.md). |
| `--physics_mode permeability --void_phases 0 1` | Use both polymers as fluid. The default void phase is 0. In Builder enter a comma-separated list such as `0,1`. |

Use a separate basename for each independent run. Reusing the same basename and stretch can replace files while appending another CSV row. Create any parent directories before invoking the CLI.

### Recipe Formatting
Recipe strings follow the format:
`type:volume_fraction:param1=value1:param2=value2:...`

### Supported Filler Types & Parameters

Pass one quoted argument per stage after `--recipe`. Each volume fraction is a fraction of the full RVE. Stages are placed in order.

> **Note:** If an optional parameter is not explicitly defined in your recipe string, the algorithm will use its default value.

| Type (`type`) | Description | Common size options (defaults) | Other options (defaults) |
| :--- | :--- | :--- | :--- |
| **`sphere`** | Perfect spherical filler. | `radius=5` | None |
| **`flake`** | Disk-like platelet. Supports orientation. | `radius=10`, `thickness=2` | `mean_dir` (0,0,1), `kappa` (0.0) |
| **`staggered`** | Multiple overlapping flakes mimicking exfoliated stacks. | `radius=15`, `layer_thickness=2` | `min_layers` (1), `max_layers` (4), `max_offset_pct` (30), `mean_dir` (0,0,1), `kappa` (0.0) |
| **`rigidfiber`** | Straight rigid cylinder. | `length=60`, `radius=2` | `mean_dir` (0,0,1), `kappa` (0.0) |
| **`flexfiber`** | Flexible fiber generated via a random walk with bending probability. | `length=90`, `radius=2` | `max_bend_deg` (90), `max_total_bends` (10) |
| **`irregfiber`** | Straight rigid fiber with an extruded irregular cross-section (e.g., C-shape, bean). | `length=60` | `shape` (`bean` via CLI; `ellipse` in Python API)*, `radius` (5.0), `ratio` (0.5), `mean_dir` (0,0,1), `kappa` (0.0)<br>*`shape` accepts: `ellipse`, `bean`, `c-shape`* |
| **`agglomerate`** | A localized bundle/agglomerate of multiple flexible fibers. | `length=90`, `radius=2` | `num_fibers` (5), `max_bend_deg` (90), `max_total_bends` (10) |

#### Common Optional Recipe Parameters (All Filler Types)
* `prop=X`: Override the physical property for this specific filler stage (for mechanics mode, separate Young's modulus and Poisson's ratio with `_`, e.g., `prop=1000.0_0.20`).
* `target_phase=A|B|any` (default: `A`): Select which background polymer phase hosts this filler (`A` = Phase 0, `B` = Phase 1, `any` = place anywhere in the matrix regardless of phase).
* `protrusion_coef=C` (default: `0.0025`): Adaptive protrusion tolerance into the non-target phase (`<= 0` forbids protrusion).
* `attraction_retries=N` (default: `0`): Enable aggregation bias in Hard-Core mode by preferring candidates that touch existing filler shells.

If the requested background phase is empty, the stage logs a warning and skips placement. For example, `single` contains no B phase. The target selects candidate centers. Use `protrusion_coef=0` to keep the initial stamp within the chosen phase.

### Orientation control
Orientation is controlled via `mean_dir` and `kappa` for `flake`, `staggered`, `rigidfiber`, and `irregfiber`.
* `kappa = 0`: Isotropic random orientation.
* `kappa > 0`: Polar alignment (vMF style) concentrated around the `mean_dir` axis.
* `kappa < 0`: Girdle/Equatorial alignment where vectors distribute in the plane perpendicular to the `mean_dir` axis (Pseudo-Watson).

> **⚠️ Note on Coordinate System for `mean_dir`:**
> You can specify `mean_dir` either by intuitive axis name (`X`, `Y`, `Z`, with optional `+` or `-`) or by raw NumPy `(Z, Y, X)` vector components:
> * `mean_dir=X` (or `mean_dir=0,0,1`) aligns with the **X-axis**.
> * `mean_dir=Y` (or `mean_dir=0,1,0`) aligns with the **Y-axis**.
> * `mean_dir=Z` (or `mean_dir=1,0,0`) aligns with the **Z-axis**.

#### Example: Aligned Rigid Fibers (Polar, X-axis)
```bash
python3 run_pipeline.py \
  --size 200 --bg_type single --physics_mode thermal --solver skip \
  --recipe "rigidfiber:0.04:length=60:radius=2:mean_dir=0,0,1:kappa=20" \
  --basename aligned_rigidfiber --csv_log results.csv
```

#### Example: Equatorial Flakes (Avoiding Z-axis)
Negative kappa biases flake normals toward the XY plane.
```bash
python3 run_pipeline.py \
  --size 200 --bg_type single --physics_mode thermal --solver skip \
  --recipe "flake:0.03:radius=14:thickness=2:mean_dir=1,0,0:kappa=-30" \
  --basename girdle_flake --csv_log results.csv
```

#### Example: Irregular Extruded Fibers (Bean-shape, Y-axis)
```bash
python3 run_pipeline.py \
  --size 200 --bg_type single --physics_mode thermal --solver skip \
  --recipe "irregfiber:0.04:length=70:radius=5:shape=bean:ratio=0.55:mean_dir=0,1,0:kappa=25" \
  --basename irregfiber_bean --csv_log results.csv
```

---

## 2. Real Image Import & Analysis

Microsimflow provides a decoupled workflow to ingest real experimental data (e.g., CT, FIB-SEM scans) and evaluate them using the exact same structure metrics and solvers as the digital twins. This is split into two independent steps to allow for trial-and-error during image thresholding.

### Step 2.1: Pre-processing & Interface Extraction (`import_image.py`)

The importer writes a segmented grid (`_final.raw`) and JSON metadata (`_meta.nf`). The example uses a TIFF stack supplied by the user.

```bash
python3 import_image.py \
  --input data/experimental_ct.tif \
  --format tiff \
  --voxel_size 5e-7 \
  --threshold 128 \
  --pattern dilation \
  --tunnel_radius 2 \
  --enforce_pbc \
  --out_dir imported_models/

```

**Key Arguments:**

* `--pattern`: Determines how interfaces are mapped.
* `erosion`: Minimizes contact core to represent high contact resistance without destroying the conduction network.
* `dilation` (default): Expands contact zones to heal voxelization defects.


* `--enforce_pbc`: Crucial for accurate FEM homogenization. Applies a 3D mirror reflection (increasing volume 8x) to enforce perfect Periodic Boundary Conditions, preventing artificial resistance walls at the bounding box edges.

### Step 2.2: Execution & Solver Analysis (`run_imported.py`)

Once the image is successfully converted into a `.raw` model, feed it into the analysis pipeline. This script reuses the core logic to guarantee 1:1 comparable metrics with the RSA-generated models.

```bash
python3 run_imported.py \
  --import_path imported_models/experimental_ct_pbc \
  --solver both \
  --physics_mode thermal \
  --advanced_metrics \
  --csv_log experimental_results.csv

```

Pass the shared prefix. The loader appends `_final.raw` and `_meta.nf` itself.

---

## 3. Recalculation Mode

Use `run_recalc.py` on a CSV whose `Basename` entries resolve to solver files (`.raw` and, where available, `.nf`). For image imports check the directory prefix first. The importer’s `_final.raw` and JSON `_meta.nf` have a different naming convention.

- Each row uses its own `Mode`. The CLI `--physics_mode` is the fallback for missing or empty modes.
- The command copies the CSV to `<csv_log>.backup` and saves successful rows incrementally. A subsequent invocation replaces that backup. Keep independent copies of the model and CSV before changing properties.
- Missing RAWs are skipped. Solver failure stops the command. Check the exit status and logs before using retained values. An earlier successful CSV value can still be present on the failed row.
- Only requested backends are refreshed. After changing a property, rerun both before comparing their results. Recalculation does not regenerate the visualization files.

**Permeability.** Keep the original phase grid (`.phases.raw`) alongside the chfem mask (`.raw`). The solver uses recorded void IDs when available. An explicit `--void_phases` override uses a temporary mask and updates the CSV selection, leaving the saved RAWs unchanged. A legacy binary-only model keeps its mask and structure metrics. It cannot be remapped without the original phases.

**Basic Recalculation:**

```bash
# Re-run both solvers and update basic metrics using the existing properties
python3 run_recalc.py --csv_log comparison_results.csv --solver both

```

**Recalculation with Advanced Metrics and Property Overwrite:**
If you want to test new physical properties (e.g., thermal conductivity) on the exact same geometries and extract heavy morphological descriptors (PoreSpy), use the `--overwrite_props` and `--advanced_metrics` flags.

```bash
# Overwrite specific properties, extract PoreSpy metrics, and re-run only the PuMA solver
python3 run_recalc.py \
  --csv_log comparison_results.csv \
  --overwrite_props \
  --prop_A "0.5" \
  --prop_inter "50.0" \
  --advanced_metrics \
  --solver puma

```

**Key Arguments for Recalculation:**

* `--overwrite_props` applies explicit A, B and interface overrides to non-permeability models. Existing properties for unspecified IDs are retained. Missing entries use mode-specific defaults.
* `--solver skip` refreshes available structure metrics without launching a solver. Omitted or unavailable advanced metrics retain existing CSV values.
* `--advanced_metrics`: Triggers PoreSpy morphological calculations (Specific Surface Area, Local Thickness, Autocorrelation Length).
* `--csv_log`: The target CSV file containing the list of models to process.

---

## 4. Rendering a Review Dashboard

For quick result review, you can render a self-contained HTML dashboard from a CSV log. The dashboard uses fixed styling, inline data bars, and client-side column sorting implemented with embedded JavaScript. No browser automation or external CDN assets are required.

```bash
python3 render_results_dashboard.py \
  --csv comparison_results.csv \
  --output comparison_results_dashboard.html \
  --sort-by Connectivity_Ratio \
  --descending

```

**What the dashboard provides:**

* A compact review table for the latest CSV results.
* Inline data bars for ratio, fraction, conductivity-like, and count columns.
* Click-to-sort column headers for quick manual inspection in a browser.
* A fully self-contained `.html` output that can be opened offline.

**Useful arguments:**

* `--csv`: Input CSV file path.
* `--output`: Output HTML file path.
* `--columns`: Optional explicit column list and order.
* `--sort-by`: Optional initial sort column.
* `--descending`: Use descending order for the initial sort.
* `--max-rows`: Maximum number of rows to include in the HTML table.
* `--title`, `--subtitle`: Optional labels for the dashboard header.
