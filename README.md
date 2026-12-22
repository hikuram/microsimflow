# microsimflow

<p align="center">
  <img src="docs/logo.png" alt="microsimflow logo" width="480">
</p>

Build voxel models of filled polymers, inspect their microstructure and evaluate thermal conductivity, electrical conductivity, elasticity or permeability with chfem and PuMA. Use the Streamlit **Builder** for interactive work, the **Importer** for image stacks, or the CLI for repeatable experiments.

## Start the app

From the repository root, in an environment with the project dependencies installed, run

```bash
python -m streamlit run app/streamlit_app.py
```

Open [localhost:8501](http://localhost:8501). For a first run, choose **Builder**, set **Solver execution** to **skip** and follow the [first model example](docs/BUILDER.md#first-model). This generates real voxel data and a CSV without invoking either solver.

### Docker

The Dockerfile installs the Python environment, builds [chfem](https://github.com/hikuram/chfem) with CUDA and 32-bit material keys, and installs PuMA from its main branch. The following example uses Bash and an NVIDIA-enabled Docker runtime. The bind mount keeps outputs in the checkout.

```bash
docker build -t microsim_env .
docker run --rm -it --gpus all -p 127.0.0.1:8501:8501 \
  -v "$PWD:/workspace" microsim_env \
  micromamba run -n base python -m streamlit run app/streamlit_app.py \
  --server.address=0.0.0.0 --server.port=8501
```

For an interactive shell, replace the command after `microsim_env` with `bash`. The Dockerfile uses CUDA 12.9.1 and `CMAKE_CUDA_ARCHITECTURES=native`. Check that the build environment can detect the target GPU.

For a manual installation, see [requirements.txt](requirements.txt) for the core packages and the [Dockerfile](Dockerfile) for the full environment. The app also imports Streamlit, Plotly and scikit-image. Advanced metrics use PoreSpy. Solver runs require `chfem_exec` on PATH or an importable `pumapy`, according to the selected backend.

### Command line

This example generates two stretches from one random sequential adsorption (RSA) placement. A fixed seed allows a separate run to reproduce the placement under the same settings and software environment.

```bash
python run_pipeline.py --size 32 --bg_type lamellar --seed 42 \
  --physics_mode electrical --solver skip --stretch_ratios 1.0 1.2 \
  --recipe "sphere:0.05:radius=1:target_phase=B" \
  --basename demo --csv_log demo.csv
```

Open `demo_L1.00.vti` in ParaView or use **Cached / saved models** in Builder. Set **CSV log path** to `demo.csv` and scan the project directory. Reusing a basename and stretch replaces the files for that step. Use a fresh basename to retain both runs.

## Choose a workflow

| Task | Guide |
| --- | --- |
| Define a sweep, inspect slices, export a model or resume after a restart | [Builder guide](docs/BUILDER.md) |
| Set up a recipe, import CT data, recalculate or build a dashboard | [CLI guide](docs/USAGE_CLI.md) |
| Locate phase grids, interpret tensor columns or migrate old results | [Output formats](docs/OUTPUT_DATA_FORMAT.md) |
| Compare solvers or plot a predefined experiment | [Experiment catalog](docs/EXPERIMENTS_CATALOG.md) |
| Understand phase selection, orientation, overlap and deformation | [RSA architecture](docs/RSA_ALGORITHM_ARCHITECTURE.md) |
| Check an installation before running a large sweep | [Validation checklist](docs/VALIDATION.md) |

The [Colab experiment notebook](microsimflow_on_colab.ipynb) and [Colab Builder notebook](builderGUI_on_colab.ipynb) have separate setup cells. The Streamlit queue and recovery controls described here belong to the local app.

## Where results live

Builder stores previews and queue state in `.gui_preview_cache/`. **Archive important models outside the cache** and keep the CSV and exported batch script alongside them. The CSV records the realized seed and results. The batch script also captures global settings needed to regenerate a sweep. For permeability, retain both the binary `.raw` and the multiphase `.phases.raw`.

The implementation is organized into [app](app/), [micro_builder](micro_builder/), [pipeline](pipeline/) and [exp](exp/). Run the [tests](tests/) with `python -m unittest discover -s tests -v`.
