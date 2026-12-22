# Output data and CSV reference

## Files for one model

For `--basename demo --stretch_ratios 1 1.004`, the two step prefixes are `demo_L1.00` and `demo_L1.004`. Each CSV `Basename` includes the stretch suffix. The table uses the first step as an example.

| File | Contents |
| --- | --- |
| `demo_build.log` | Shared background and placement information for this invocation |
| `demo_L1.00.nf` | chfem text input with dimensions, voxel size, analysis type and properties |
| `demo_L1.00.raw` | Headerless uint8 solver grid. In permeability mode, 0 is solid and 1 is fluid. Other modes retain phase IDs. |
| `demo_L1.00.phases.raw` | Original permeability phase IDs, same shape and order as the solver grid |
| `demo_L1.00.vti` | Phase grid with any imported chfem fields. Alternative writers use `.pv` or `.arrow`. |
| `vtm/demo_L1.00.vtm`, `vtm/demo.pvd` | Relative links to VTI files for the stretches in the current invocation. Preserve the directory layout. |
| `demo_L1.00_slice.png` | Central Z thumbnail. IDs 4 and higher share one color. |
| `demo_L1.00_metrics.txt` | chfem output log when that solver runs successfully |
| `demo_L1.00_gui.json` | Metadata added by Builder after successful execution. Standalone CLI runs omit this file. |

The Builder cache adds a settings hash to the base name. It can be cleaned automatically. See [recovery and transfer](BUILDER.md#recover-or-transfer-work) for archival options.

### Read phase IDs

The NF `%image_dimensions` line and CSV `Grid_Size` list X, Y, Z. NumPy reads the C-order bytes with X varying fastest. For a normal generated model, run this example from the directory containing `demo.csv` from the [README](../README.md#command-line).

```python
import csv
from pathlib import Path
import numpy as np

with open("demo.csv", newline="", encoding="utf-8") as stream:
    row = next(csv.DictReader(stream))
nx, ny, nz = map(int, row["Grid_Size"].split("x"))
ext = ".phases.raw" if row["Mode"] == "permeability" else ".raw"
path = Path(row["Basename"] + ext)
grid = np.fromfile(path, dtype=np.uint8).reshape(nz, ny, nx)
print(grid.shape, np.unique(grid, return_counts=True))
```

Append the extension to the full prefix. A generic suffix replacement can accidentally remove the decimal part of the stretch. IDs 0 and 1 denote polymers A and B, 2 the secondary interface, 3 the primary interface and 4 onward the filler stages. A legacy binary mask cannot recover these phase IDs.

## VTI fields

The structural `Phase` array contains cell data. During generation, the chfem backend can also export physical fields. The uppercase suffix identifies the applied loading direction. A lowercase suffix identifies a component of the response.

| Mode | Example scalar field | Example derived field | Example component |
| --- | --- | --- | --- |
| Thermal | `Temperature_X` | `Heat_Flux_X_Norm` | `Heat_Flux_X_y` |
| Electrical | `Potential_X` | `Electric_Current_X_Norm` | `Electric_Current_X_y` |
| Mechanics | — | `Stress_X_VonMises`, `Displacement_X_Norm` | `Stress_X_yz` |
| Permeability | `Pressure_X` | `Velocity_X_Norm` | `Velocity_X_z` |

Use `--vti_fields norm` (default) for derived scalars, `components` for split components, `both` for both representations or `off` for geometry only. Available scalar fields such as pressure are retained in every enabled mode. Check the pipeline log if expected arrays are absent. PuMA-only runs do not populate these additional arrays.

## CSV output reference

`run_pipeline.py` appends by column name and can extend older headers. Existing rows receive empty cells for new columns. Repeated basenames can refer to files that have since been replaced. Keep a separate directory and CSV for independent studies.

### Core metadata columns

- `Basename` and `Slice_Image` record the model prefix and thumbnail path.
- `Grid_Size` gives the deformed dimensions. `Voxel_Size_m` gives the voxel edge length in meters.
- `BG_Type`, `Base_Rotation`, `Recipe` and `Seed` describe the background, stage definitions and concrete random seed. Other settings such as feature size require the original command or exported script.
- `Mode` selects thermal, electrical, mechanics or permeability. `Solver` records the original run selection. Recalculation may refresh only one backend.
- `Stretch_Ratio`, `Stretch_Axis` and `Poisson_Ratio` describe deformation. The ratio at unit stretch has `N/A` in the Poisson column.
- `Void_Phases` lists fluid phase IDs for permeability. Parse the CSV with a CSV reader because this cell can contain commas.
- `Placement_Logs` summarizes processing stages and timings.

### Phase-fraction columns

* `PolymerA_Frac`, `PolymerB_Frac`: Volume fractions of polymer phases 0 and 1.
* `Secondary_Inter_Frac`: Volume fraction of the secondary interface phase.
* `Primary_Inter_Frac`: Volume fraction of the primary interface phase.
* `Filler_Frac`: Total volume fraction of all filler IDs (`>= 4`).

### Structure descriptor columns

These values are computed as a lightweight post-process from the final voxel grid. They are
meant to track conductive-network trends, not to reconstruct the exact RSA placement history.

* `Contact_Ratio`: `primary interface voxels / filler voxels`
* `Tunneling_Ratio`: `secondary interface voxels / filler voxels`
* `Connectivity_Ratio`: `largest 6-neighbor conductive cluster / all conductive candidate voxels`
* `N_Contact_Voxels`: Number of primary interface voxels.
* `N_Tunnel_Voxels`: Number of secondary interface voxels.
* `N_Filler_Voxels`: Number of filler voxels across all filler IDs.
* `N_Conductive_Candidate_Voxels`: Number of voxels in the conductive mask (`filler + primary + secondary`).
* `N_Largest_Cluster_Voxels`: Size of the largest 6-neighbor connected conductive cluster.
* `N_Conductive_Clusters`: Number of connected components in the conductive mask.

### Advanced morphology columns (PoreSpy)

These metrics evaluate the precise geometric and spatial distribution of the filler network. Because they rely on intensive 3D morphological operations (via `PoreSpy` and `scipy.ndimage`), they are only computed if the `--advanced_metrics` flag is passed.

* `Specific_Surface_Area`: Sum of measured region surface areas divided by their summed physical volume (1/m). Influences Kapitza (interfacial) thermal resistance.
* `Mean_Sphericity`: Average sphericity of the individual filler particles or clusters. Useful for tracking agglomeration or particle deformation.
* `Local_Thickness_Mean`: Mean PoreSpy local-thickness value on filler voxels times the voxel size. Computed with Periodic Boundary Condition (PBC) padding to prevent boundary underestimation.
* `Autocorrelation_Length`: The characteristic distance (in meters) at which the two-point correlation function drops to $1/e$ of the initial volume fraction. Represents the spatial clustering scale of the fillers.

### Solver result columns

* `chfem_Time_s`, `puma_Time_s`: Solver wall time recorded by each backend.
* `chfem_Txx` ... `chfem_Txy`: Homogenized tensor components from chfem.
* `puma_Txx` ... `puma_Txy`: Homogenized tensor components from PuMA.

| Mode | chfem | PuMA |
| --- | --- | --- |
| Thermal or electrical | Three diagonal values | Three diagonal values |
| Mechanics | Six diagonal stiffness entries | Six diagonal stiffness entries |
| Permeability | Three diagonal values | Three diagonal values plus yz, zx and xy |

Column order is xx, yy, zz, yz, zx, xy. In mechanics the last three entries are diagonal shear terms of a 6×6 matrix. Blank cells indicate unreported values. See [recalculation](USAGE_CLI.md#3-recalculation-mode) before comparing results after an override.

### Interpreting missing and zero values

- `--skip_structure_metrics` on generation writes zeros for the basic descriptors and skips the advanced calculation. Check the command before interpreting a zero as a measurement.
- `--advanced_metrics` requests PoreSpy calculations. An unavailable metric is blank on generation. Recalculation preserves an earlier value if that metric is omitted or unavailable.
- A legacy permeability mask retains previously recorded structure metrics. The two mask labels describe solid and fluid only.
- The six-neighbor connectivity fraction measures cluster size. A large cluster need not span the cell in the loading direction.
