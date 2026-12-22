# Batch Experiments & Plotting

Exp 0–10 use experiment-specific CSV logs and separate plotting scripts. [Exp 11–14](#microstructure-checks) save their own tables and figures in each result directory.

## Choose an experiment path

Use [Builder](BUILDER.md) for custom combinations of filler stages, fractions, seeds and stretches. The exported Python batch includes **all** queue rows and shares RSA placement across stretches within a recipe and seed. Run it from the project root. A new numbered directory separates the model files, while the configured CSV can still accumulate rows across runs.

Use the scripts below for predefined sweeps. To inspect a small Exp 8 command set without launching the solvers, run

```bash
python exp/run_exp8_compare_spheres.py --dry-run --size 32 --seeds 42 --vfs 0.05 --radius 1
```

The dry run creates a numbered directory and skips aggregation. For a solver comparison, keep the geometry, seed, phase properties and boundary conditions fixed. Check the actual solver output and the number of valid pairs in the report. A failed invocation may leave no row for a requested case. See [validation](VALIDATION.md) before running a full series.

## Exp 0–10 · Parameter sweeps

```bash
python3 exp/run_exp0_percolation.py     # Standard percolation sweep (length, radius, volume fraction)
python3 exp/run_exp1_agglom.py          # Agglomeration sweep (fiber entanglement and clustering effects)
python3 exp/run_exp2_gyroid.py          # Gyroid background sweep (evaluating double percolation)
python3 exp/run_exp3_hybrid.py          # Hybrid synergy sweep (mixing fibers and flakes)
python3 exp/run_exp4_scale_check.py     # RVE scale, spatial resolution, and computational cost validation
python3 exp/run_exp5_morphology.py      # Phase morphology effects (Lamellar, Cylinder, Gyroid, Sea-Island)
python3 exp/run_exp6_filler.py          # Filler shape reinforcement comparison (Sphere, Flake, Fiber)
python3 exp/run_exp7_shape_stretch.py   # Microstructure deformation under mechanical stretching

# Benchmark & Verification Experiments (chfem vs PuMA)
python3 exp/run_exp8_compare_spheres.py      # Solver comparison for spheres across varying interface profiles
python3 exp/run_exp9_compare_fibers.py       # Solver comparison for isotropic fibers across interface profiles
python3 exp/run_exp10_compare_orientation.py # Orientation benchmark evaluating solver accuracy across varying vMF concentration (kappa) levels
```

> **Note on Benchmarks (Exp 8-10):** These scripts automatically generate `PASS/FAIL` markdown reports and detailed CSV summaries. They verify the consistency between `chfem` and `PuMA` using configured log10-difference thresholds and anisotropy checks.

### Plotting Exp 0–10

Once experiments are complete, visualize trends and extract structural insights using plotting scripts:

```bash
python3 exp/plot_exp0_percolation.py
python3 exp/plot_exp1_agglom.py
python3 exp/plot_exp2_gyroid.py
python3 exp/plot_exp3_hybrid.py
python3 exp/plot_exp4_scale_check.py
python3 exp/plot_exp5_morphology.py
python3 exp/plot_exp6_filler.py
python3 exp/plot_exp7_shape_stretch.py
python3 exp/plot_exp8_compare_spheres.py
python3 exp/plot_exp9_compare_fibers.py
python3 exp/plot_exp10_compare_orientation.py
```

## Microstructure checks

Run from the repository root. Each script writes its own `config.json`, CSV files and figures to a numbered directory such as `result_exp11_01/`. Use `--output-dir` for a new directory or `--help` for options. Only Exp 13 runs solvers.

```bash
python exp/run_exp11_interface_pbc.py
python exp/run_exp12_orientation_tensor.py
python exp/run_exp13_resolution.py --solvers skip
python exp/run_exp14_rsa_jamming.py
```

### Exp 11 · Interfaces and periodic boundaries

Fixed spheres and single voxels test isolation, near contact, face, edge and corner contact, and overlap on a 48³ grid. The script translates each configuration across periodic boundaries and compares the core, shell and final phase grids in electrical and thermal modes.

Read `Verdict` in `exp11_interface_pbc_results.csv` and `exp11_cleanup_results.csv`. The latter checks that electrical cleanup preserves an anchored bridge and removes an isolated voxel. Use the per-case NPZ files to locate mismatches.

### Exp 12 · Fiber orientation

Compare the expected orientation tensor with sampled directions, accepted fiber centerlines and principal axes of voxelized stamps. Each fiber has equal weight. Input vectors use ZYX order and reported tensors use physical XYZ axes.

The default X sweep covers 9 and 12 vol% at seven κ values and three seeds, with additional Y and Z checks. In `exp12_orientation_tensor_results.csv`, compare the `theory_`, `sample_`, `accepted_` and `raster_` values of `Aparallel`. The order parameter is P₂ = (3A∥ − 1)/2. Individual directions are in `exp12_accepted_fibers.csv`.

### Exp 13 · Resolution at fixed geometry

The same sphere centers and 80 nm radius are sampled on 64³, 128³ and 256³ grids in a 1.28 µm cube. The thin shell, thick shell and contact radii stay at 20, 40 and 20 nm. This experiment scales both shells independently of the [standard RSA rule](RSA_ALGORITHM_ARCHITECTURE.md#2-high-performance-placement-logic-the-rsa-core). Cleanup still acts at voxel scale, so phase fractions and connectivity can change with resolution.

`--solvers skip` writes geometry and `exp13_resolution_structure.csv`. Omit the flag to compare chfem, PuMA FVM and PuMA FEM with both interfaces assigned either filler or matrix conductivity. For a smaller comparison, run

```bash
python exp/run_exp13_resolution.py --sizes 64 128 --profiles all_filler --solvers chfem puma-fv puma-fe
```

Inspect `Status` in `exp13_resolution_conductivity.csv`. Only `OK` rows contribute to the conductivity plot.

### Exp 14 · RSA jamming and overlap

The default sweep places radius-4 spheres on a 64³ grid from 10 to 60 vol% with three seeds. Check `Target_reached` in `exp14_rsa_jamming_results.csv`, then compare attempts and placement time with the following fractions.

| Column | Fraction measured |
| --- | --- |
| `Soft_core_ratio` | Accepted placements made in Soft-Core mode, including those without overlap |
| `Placement_overlap_ratio` | Accepted placements that actually overlap an earlier particle |
| `Unique_overlap_fraction_of_filler` | Occupied sites marked as overlapping, counted once per site |

Orange in the montage marks overlap flags before interface construction.
