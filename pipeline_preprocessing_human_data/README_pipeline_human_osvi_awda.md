# Human Demonstration Preprocessing for OSVI-AWDA

This pipeline converts synchronized human demonstrations into OSVI-AWDA-compatible trajectories with 3D positions and gripper labels. It uses the [Hand Object Detector](https://github.com/ddshan/hand_object_detector) to detect the grasp event from the LEFT camera and reconstruct the hand trajectory from FRONT RGB-D observations. Two configurations are provided: **Pick-and-Place** and **Nut Assembly**.

## 1. Installation

The reference environment is Ubuntu 24.04.4 LTS (ARM64/aarch64), NVIDIA GB10, driver 580.173.02, Python 3.10.22, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, CUDA 13.0 (NVCC 13.0.88) and GCC 13.3.0. Install Miniforge/Conda, a compatible NVIDIA driver, the CUDA development toolkit and a C/C++ compiler before proceeding. The pinned `requirements.txt` reproduces the exported Python package versions; system packages and drivers are installed separately. Other hardware/architectures may require a different PyTorch/CUDA build and adapted dependency versions.

```bash
git clone https://github.com/fede1202/hand_object_detector.git
cd hand_object_detector
export REPO="$PWD"
export PIPE="$REPO/pipeline_preprocessing_human_data"

conda create -n handobj_new -c conda-forge python=3.10.22 pip
conda activate handobj_new
python -m pip install -r "$PIPE/requirements.txt"

# Build the detector's native CUDA extension from this checkout.
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
python -m pip install --no-build-isolation --no-deps -e "$REPO/lib"

python -c 'import torch, cv2, h5py; from model import _C; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
python -m pip check
```

The builder requires the fork's CSV exporter (`demo.py` and `hand_detection_export.py`, available since [commit c711c59](https://github.com/fede1202/hand_object_detector/commit/c711c59ad80f086edc39c4d652b33ab3cca057cf)). The CUDA wheel index in `requirements.txt` is a proposed source: the original installation indexes were not recorded. If a pinned ARM64 wheel is unavailable, obtain it from the original distribution source. Clean installation on a second machine has not yet been validated.

Download the [100K ResNet-101 checkpoint](https://drive.google.com/open?id=166IM6CXA32f9L6V7-EMd9m8gin6TFpim) and place `faster_rcnn_1_8_89999.pth` in `models/res101_handobj_100K/pascal_voc/` (create the directory if needed).

The original PKL files also require the `Trajectory` class from the experimental version of Multi-Task-LFD-Training-Framework. Clone the fork alongside the detector and check out the recorded revision:

```bash
git clone https://github.com/fede1202/Multi-Task-LFD-Training-Framework.git "$REPO/../Multi-Task-LFD-Training-Framework"
export LFD_ROOT="$(realpath "$REPO/../Multi-Task-LFD-Training-Framework")"
git -C "$LFD_ROOT" checkout 4d253e0a9c24c4bb42f7102bf821b42a500942d6
export PYTHONPATH="$LFD_ROOT/training/multi_task_il:$LFD_ROOT/training:${PYTHONPATH:-}"
```

Only the modules needed for PKL deserialization are required here, not the full training environment. Set `REPO`, `PIPE`, `LFD_ROOT` and `PYTHONPATH` again in new terminal sessions.

## 2. Input and output

Organize trusted input PKLs as `dataset_root/task_XX/trajNNN.pkl` (numeric task suffix required for the Nut release script). Each PKL contains `data['traj']`, with `len(traj)`, `traj.get(t)['obs']` and `traj._data[t] = (obs, reward, done, info, action)`.

| Observation key | Expected format |
| --- | --- |
| `camera_front_image` | 672 × 376; uncompressed BGR image |
| `camera_lateral_left_image` | Synchronized LEFT image; uncompressed RGB or encoded image |
| `camera_front_depth` | Aligned depth array `(376, 672)` in meters |

The output PKL retains the original metadata, observations and length, updates `obs['eef_pos']` and stores `action = [x, y, z, qx, qy, qz, qw, gripper]`. XYZ is in `base_link` (meters), orientation is fixed to `[0, 0, 1, 0]`, and the gripper is open before grasp, closed until the penultimate frame and open at the final original frame. Missing hand positions are interpolated; insufficient valid positions cause an error. Only load trusted PKLs.

## 3. Run the pipeline

Activate `handobj_new` and use Bash from the repository root. Select **one** configuration below and replace the example absolute paths. For Pick-and-Place, the experimental input is the already reduced dataset `human_reduced`. If needed, truncate an original trajectory with `reducing_dataset.py --input INPUT.pkl --output OUTPUT.pkl --last-frame N` (zero-based inclusive final frame, selected per trajectory). Nut Assembly uses the original full trajectories.

### Pick-and-Place

```bash
INPUT=/absolute/path/to/human_reduced
OUTPUT=/absolute/path/to/human_osvi_front_grasp_final
WORK=/absolute/path/to/pick_debug
SCRIPT=process_human_osvi_front_grasp.py
PARAMS=(--max-match-distance-px 40 --left-max-slope=-0.4
        --front-object-max-distance-px 50 --depth-patch 7
        --grasp-offset-xyz -0.02876 0.01188 -0.06229)
```

### Nut Assembly

```bash
INPUT=/absolute/path/to/nut_assembly
OUTPUT=/absolute/path/to/nut_assembly_osvi_full_release_x
WORK=/absolute/path/to/nut_debug
SCRIPT=process_human_osvi_front_grasp_nut_release.py
PARAMS=(--max-match-distance-px 60 --front-object-max-distance-px 60
        --depth-patch 3 --grasp-offset-u-px 0 --grasp-offset-v-px -21
        --hand-fallback-offset-u-px 10 --hand-fallback-offset-v-px 37
        --grasp-offset-xyz 0 0 0 --release-shift)
```

Nut Assembly uses pixel offsets before sampling depth and disables the LEFT slope constraint. Omit `--release-shift` to disable the task-specific descent/release correction. The older `process_human_osvi_front_grasp_nut.py` is an alternative without integrated release correction and has a different fallback interface.

### Process one trajectory

After selecting the configuration, define the following function in the same shell. The detector is run automatically by the builder.

```bash
process_traj() {
  local PKL="$1"; shift
  local TASK TRAJ DEBUG
  TASK=$(basename "$(dirname "$PKL")")
  TRAJ=$(basename "$PKL" .pkl)
  DEBUG="$WORK/$TASK/$TRAJ"
  mkdir -p "$DEBUG"
  python "$PIPE/$SCRIPT" \
    --pkl "$PKL" --output-pkl "$OUTPUT/$TASK/$TRAJ.pkl" \
    --work-dir "$DEBUG" --repo "$REPO" --utils "$PIPE" \
    --open-value 0 --closed-value 1 --hand-thresh 0.5 \
    --object-thresh 0.5 --pick-delay 2 \
    "${PARAMS[@]}" "$@" 2>&1 | tee "$DEBUG/pipeline.log"
  return "${PIPESTATUS[0]}"
}

# Test PKL compatibility (replace with an existing trajectory).
python - "$INPUT/task_01/traj000.pkl" <<'PYTHON'
import pickle, sys
with open(sys.argv[1], 'rb') as f:
    traj = pickle.load(f)['traj']
print(type(traj), len(traj), list(traj.get(0)['obs']))
PYTHON

process_traj "$INPUT/task_01/traj000.pkl"
```

### Process the entire dataset

```bash
for PKL in "$INPUT"/task_*/traj*.pkl; do
  [[ -f "$PKL" ]] || continue
  TASK=$(basename "$(dirname "$PKL")")
  TRAJ=$(basename "$PKL" .pkl)
  if [[ -f "$OUTPUT/$TASK/$TRAJ.pkl" && -f "$WORK/$TASK/$TRAJ/human_osvi_build_report.json" ]]; then
    echo "[SKIP] $TASK/$TRAJ"; continue
  fi
  process_traj "$PKL" || echo "[FAILED] $TASK/$TRAJ"
done
```

Use these portable commands instead of the original `run_all_nut_assembly.py`, which contains machine-specific paths. Do not apply `shift_nut_release_x.py` again to trajectories already corrected with `--release-shift`.

## 4. Configuration

Values are the experimental settings documented in the original Pick-and-Place command and the Nut Assembly batch runner, not necessarily script defaults. Run `python "$PIPE/$SCRIPT" --help` for all options.

| Argument | Pick-and-Place | Nut Assembly | Purpose |
| --- | --- | --- | --- |
| `--hand-thresh`, `--object-thresh` | 0.5 / 0.5 | 0.5 / 0.5 | Detection confidence |
| `--max-match-distance-px` | 40 | 60 | LEFT hand-object distance (px) |
| `--left-max-slope` | -0.4 | Not applied | LEFT directional constraint |
| `--front-object-max-distance-px` | 50 | 60 | FRONT hand-object distance (px) |
| `--front-object-min-score` | Object threshold | Same | Separate FRONT object threshold |
| `--pick-delay` | 2 | 2 | Frames between detected contact and grasp |
| `--depth-patch` | 7 | 3 | Odd median depth window side length |
| `--min-valid-depth` | 0.5 | 0.5 | Minimum valid-depth fraction |
| `--min-depth`, `--max-depth` | 0.15 / 2.5 | Same | Valid depth range (m) |
| `--grasp-offset-xyz` | -0.02876, 0.01188, -0.06229 | 0, 0, 0 | Hand fallback correction in base frame (m) |
| `--grasp-offset-u-px`, `--grasp-offset-v-px` | — | 0 / -21 | Object-based grasp pixel correction |
| `--hand-fallback-offset-u-px`, `--hand-fallback-offset-v-px` | — | 10 / 37 | Hand-based grasp pixel correction |
| `--open-value`, `--closed-value` | 0 / 1 | 0 / 1 | Gripper labels |
| `--release-shift` | — | Enabled | Nut-specific descent/release correction |
| `--roi-json` | Optional | Optional | Rectangular ROI configuration |
| `--pick-frame` | Optional | Optional | Override LEFT detection frame; delay still applied |
| `--manual-object-frame` | — | Optional | Force FRONT object search at given frame |
| `--skip-object-grasp` | Optional | Optional | Force hand-based grasp fallback |
| `--skip-detection`, `--overwrite` | Optional | Optional | Reuse raw detections / replace existing output |

### Adapting to new data

- **ROI:** `--roi-json` accepts rectangles `[x_min, y_min, x_max, y_max]`, e.g. `{"front":[93,63,648,368],"left":[0,-1,668,333]}`. The hardcoded LEFT polygon in `ROI_POLYGONS` takes precedence: edit it or remove its entry to use the JSON rectangle. Coordinates are original image pixels.
- **Calibration:** update `W`, `H`, `FX`, `FY`, `CX`, `CY` and `T_BASE_CAMERA` in `reconstruct_right_hand_3d.py` when changing the FRONT camera; update the builder's ROI image dimensions as well. Depth must align with RGB and be in meters.
- **Input and geometry:** adapt image keys/encodings in `extract_images()` as needed. The pick detector assumes right hand (`side=1`), portable object (`contact_state=3`); Pick-and-Place additionally requires `dx < 0`, `dy > 0`, and the slope constraint. Recalibrate offsets, distances, delays and `TOP_DOWN_QUAT` for new objects or robot conventions.
- **Nut release:** `screen_shift_by_task` and `screen_width=2800` in the release builder are setup-specific. At FRONT width 672, tasks 0/3/6 receive +42.96 px and 1/4/7 receive +21.84 px; other IDs receive zero. Recalibrate or disable the shift for a new task layout.
- **Detector:** the builders hardcode ResNet-101, `pascal_voc`, checkpoint `1_8_89999` and CUDA. Edit the detector subprocess call to change these settings.

## 5. Reuse detections and verify results

Rerun a trajectory using the same raw CSVs (add `--overwrite` only if replacing a prior output):

```bash
process_traj "$INPUT/task_01/traj000.pkl" --skip-detection --overwrite
```

`--skip-detection` requires `hand_detections.csv` and `object_detections.csv` in both `front/` and `left/` under the trajectory's work directory. Raw detections must match the input images and frame indices. Rerun detection if images, model or lower confidence thresholds change. ROI filtering is reapplied even when detection is skipped.

Inspect `human_osvi_build_report.json`, `pick_matched_timeline.csv`, `grasp_candidates.csv`, `reconstruction_diagnostics.csv` and `final_waypoints.csv` in the work directory. Reproject the final trajectory on the first FRONT frame:

```bash
python "$PIPE/plot_osvi_pkl_on_front.py" \
  --pkl "$OUTPUT/task_01/traj000.pkl" \
  --output "$WORK/task_01/traj000/traj_on_front_final.png" \
  --geometry-script "$PIPE/reconstruct_right_hand_3d.py" \
  --pick-json "$WORK/task_01/traj000/human_osvi_build_report.json" \
  --show-index --state osvi
```

Check grasp selection, interpolated positions and waypoint jumps before processing the entire dataset. Generated trajectories are training labels, not validated robot motion commands.

## Reference

Shan, D., Geng, J., Shu, M., and Fouhey, D. F. *Understanding Human Hands in Contact at Internet Scale*. CVPR 2020. See the [original detector repository](https://github.com/ddshan/hand_object_detector) for citation and model details.
