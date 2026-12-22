# Streamlit Builder

[Start the app](../README.md#start-the-app) and choose **Builder**. Sidebar settings apply to the whole queue. Each row contains its own recipe, stretch ratio, seed and status.

## First model

1. In the sidebar, set **Grid size** to `32`, **Background type** to `lamellar`, **Physics mode** to `electrical` and **Solver execution** to `skip`. Set **CSV log path** to a fresh name such as `builder_demo.csv`.
2. In **1. Recipe and sweep**, choose `sphere`. Enter `radius=1:target_phase=B` in the parameter field. Set both Vf limits to `0.05` and use one step. Vf is the fraction of the entire volume, so this requests 5 vol%.
3. Set the stretch limits to `1.00` and `1.20` with two steps. Set seed **Start** to `42` and **Count** to `1`. Click **Generate and append**. Expect two rows with the same recipe and seed.
4. In **2. Execute and preview**, choose **Queue & execute** and click **Run all pending steps**. Both stretches use one placement. The last successful group opens for inspection.
5. Compare the two models using **Target step** and **Stage preview**. Check the realized **Filler Vf** and dimensions. With `skip`, solver columns stay blank.
6. In **3. Dashboard**, generate the HTML report from the selected CSV. Refresh it after new results arrive.

## Design a sweep

**Add stage** places another filler in the same model. Each stage has a separate Vf range. The queue combines the stage ranges with the shared stretches and seeds. Two Vf values for spheres, three for fibers, two stretches and two seeds usually give 24 rows and 12 placement groups. Zero-Vf stages are omitted. Identical recipes and seeds can merge into the same group.

| Control | How to use it |
| --- | --- |
| Parameters | Enter colon-separated options such as `length=30:radius=1:mean_dir=X:kappa=20:target_phase=A`. The type and Vf have separate inputs. |
| `target_phase` | Choose `A` (default), `B` or `any`. For strict confinement during placement, set `protrusion_coef=0`. An empty target phase skips the stage. Check the build log and realized fraction. |
| Default filler prop | Copied into newly generated recipes unless a stage supplies `prop=`. Editing the default leaves existing recipe text intact. Check existing properties when switching physics, especially the two-value mechanics format. |
| Seed | A nonnegative start generates consecutive seeds. With `-1`, Builder assigns a concrete seed per replicate when appending the sweep. Separate execution of stretches then uses that same seed. |
| Stretch | Each ratio is applied to the reference placement. In a single run the CLI reuses the placement. A later invocation regenerates it from the seed. |

See the [recipe reference](USAGE_CLI.md#recipe-formatting) for all supported shapes.

## Run and resume

| Status | Run all pending steps | Meaning |
| --- | --- | --- |
| Pending | Included | New row or changed conditions |
| Running | In progress | Wait for the active invocation to finish |
| Completed | Skipped | The pipeline returned successfully with the selected solver setting, including `skip` |
| Interrupted | Included | A saved Running row was reopened |
| Error | Included | The invocation returned a nonzero status. Inspect the execution log. |
| Evicted | Skipped | A required cache file is missing. Use **Run selected step** to rebuild. |

**Stage preview** only opens existing files. **Run selected step** runs the chosen row regardless of status. **Run all pending steps** groups eligible rows by recipe and seed, then passes their distinct stretches to one CLI process. A failed group stops the batch. All rows in that group share the exit status. Earlier stretches may already have written CSV rows, so check for duplicate basenames after retrying.

Editing Recipe, Stretch or Seed resets the affected row. Changing a global run setting such as solver, matrix property, export format or CSV path resets completed and evicted rows to Pending. To reuse an existing grid for a property study, see [recalculation](USAGE_CLI.md#3-recalculation-mode).

## Recover or transfer work

| What you have | Action | What survives |
| --- | --- | --- |
| Current project directory | Reopen Builder with the same working directory | Queue and saved sidebar settings in `.gui_preview_cache/.builder_queue_state.json`. Check older queues manually if settings are missing. |
| Results CSV | **Import queue from CSV**, then **Append** or **Replace** | Recipe, stretch and seed as Pending rows. Global settings remain those in the sidebar. A missing seed may be recovered from a name containing `seed42`. Otherwise a new seed is assigned. |
| Result folder | **Cached / saved models**, choose a directory and **Open 3D / 2D preview** | Grid and available metadata. **Restore recipe to queue** creates a Pending row using the current sidebar settings. |
| Upcoming batch | **Export batch Python script (.py)**, then run the downloaded script from the repository root | The entire queue, including completed rows, plus run settings. The script creates a numbered results directory and uses the configured CSV path. |

The browser scans subdirectories. Keep the NF file for dimensions and the `_gui.json` sidecar for Builder metadata. CSV values are matched by resolved model path. If a folder moves, update the corresponding CSV paths before relying on the displayed solver values. The last matching CSV row wins.

The queue file is shared by sessions using the same project directory. Avoid concurrent edits from separate tabs. Before retrying an Interrupted row, check whether the previous process is still running.

### Cache controls

The cleanup policy groups a model's stretches and companion files. It targets a 512 MiB limit and a seven-day age threshold when cleanup runs. A protected preview can keep usage above the target. The cache is temporary.

- **Clean now** runs cleanup with the active preview protected.
- **Clear all** removes preview files and resets Completed and Evicted rows to Pending.
- **Clear queue** removes queued rows. **Reset** also clears session state and deletes the saved queue. Saved models can still be opened separately.
- **Prepare cache ZIP** creates a snapshot. Prepare it again after changes. Download the CSV separately.

## Inspect and export

| Need | Recommended action |
| --- | --- |
| Inspect voxel contacts | Choose **Voxel (WebGL2 1:1)**. Use the XYZ gizmo and **Phases & Clip** to expose the region. WebGL2 accepts IDs 0–15. When higher IDs occur, a warning lists hidden phases. Inspect them with Plotly or 2D. |
| Compare geometry representations | Switch between **Smooth (Isosurface)** and **Voxel (Box)**. Check the reported stride and mesh step before interpreting thin bridges. Use **Detail Crop** for local inspection. |
| Inspect a cross-section | Select Z (XY), Y (XZ) or X (YZ). With **Show 2D slice in 3D** off, the slice updates independently. **Current 2D slice (.png)** saves the selected plane with the viewer palette and one pixel per voxel. |
| Share a model | Enable **Prepare export downloads**. Choose an offline HTML view, the saved grid or a model ZIP. Browser-local camera and clipping changes may need to be reapplied when reopening HTML. |
| Archive a stretch series | Keep the complete output folder, including `vtm/` and all referenced grids. A single-step ZIP can include a PVD referencing other steps. |

The bundle's `_slice.png` remains the original central Z thumbnail with a shared filler color. Download the current PNG separately for figures that distinguish filler types. For legacy binary permeability data, Builder offers the bundle and warns that the original phases are unavailable.

[Output formats](OUTPUT_DATA_FORMAT.md) · [Validation checklist](VALIDATION.md)
