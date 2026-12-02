# FLOTO-GUI

Interactive PyQt5 desktop application and explainability toolkit for the FLOTO post-TAVI pacemaker prediction model.
The `floto_gui` package bundles two functionalities:

- **Desktop GUI** (`src/floto_gui/ui`) for visualizing and exploring FLOTO multimodal cardiology data and predictions
- **Explainability** (`src/floto_gui/explainability`) with SHAP, Integrated Gradients, and evaluation utilities

> [!IMPORTANT]
> Research prototype developed as part of the [FLOTO](<https://fed-learning.org/>) project. Not intended for clinical use.

## Quick Start

```bash
# 1. Clone this repository
git clone --recurse-submodules https://github.com/YFrisch/FLOTO-GUI.git 
cd FLOTO-UX

# 2. Create an environment and install the application with development tools, e.g.,
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"

# 3. Configure external resources (see "Configuration" below)
#    Copy the bundled default and set FLOTO_GUI_CONFIG (see "Configuration")

# 4. Run the GUI
floto-gui

# 4b. Or explore explainability functions
floto-explain --help
```

## Prerequisites

- **Python** `>=3.11,<3.13`
- Python packages declared in [`pyproject.toml`](./pyproject.toml)
- External model repositories:
  - [fairseq-signals](https://github.com/Jwoo5/fairseq-signals.git)
- A suitable dataset (see [Configuration](#configuration) for the expected folder structure)
- A trained FLOTO model checkpoint (federated or site-specific, see [Configuration](#configuration))

## Source architecture

All importable code lives below `src/floto_gui`:

| Package | Responsibility |
|---|---|
| `domain` | Patient, prosthesis, and application-state objects |
| `controllers` | Qt signal orchestration without model construction |
| `services` | Shared datasets, models, predictions, explanations, and I/O |
| `ui` | PyQt widgets and visualization only |
| `explainability` | Focused evaluation, SHAP, Integrated Gradients, runtime, and CLI modules |
| `ml` | Replaceable inference dataset, feature extractors, fusion strategies, classifiers, and checkpoint loading |

`floto_gui.ml.floto_model` and `floto_gui.explainability.analysis` are small
compatibility facades. New code should import from the focused modules. The ML
classes retain their original module attribute names (`ct_feature_extractor`,
`ecg_feature_extractor`, `fusion_module`, and `classifier`) so existing state
dictionaries remain compatible.

`floto_gui.ml.backend.PredictionBackend` is the application-facing boundary.
Alternative model implementations can be injected into `ModelLoader` without
changing controllers or UI code. `ModelService` owns the shared model resources;
services and controllers must receive dependencies rather than constructing
additional model loaders.

The GUI does not patch `fairseq-signals`. Its ECG adapter sets
`feature_grad_mult=1.0` when constructing the encoder. This preserves the
upstream behavior and model output while retaining input gradients required by
Integrated Gradients.

## Configuration

The bundled template is [`src/floto_gui/resources/config/default.yaml`](./src/floto_gui/resources/config/default.yaml). Copy it outside the source tree, edit the machine-specific paths, and point the application to it:

```bash
cp src/floto_gui/resources/config/default.yaml config.local.yaml
export FLOTO_GUI_CONFIG="$PWD/config.local.yaml"
```

The top-level `device` setting defaults to `auto`, which selects CUDA when it is
available. Set `device: cpu` in the YAML file or export
`FLOTO_GUI_DEVICE=cpu` to force the low-memory CPU path. The environment value
takes precedence over the YAML setting.

```yaml
prediction_location: Heidelberg

visualization:
  ct:
    max_3d_dimension: 192

explainability:
  modality_shapley:
    missing_reference: learned_tokens
  occlusion:
    ct:
      patch_size: [16, 16, 16]
      stride: [8, 8, 8]
      baseline: gaussian_blur
      encoder_batch_size: 2
    ecg:
      sample_rate_hz: 500
      window_ms: 200
      stride_ms: 100
      baseline: zeros
      encoder_batch_size: 32
    demographics:
      baseline: normalized_zero
      encoder_batch_size: 32

path:
  dataset_path:                 "<path/to/TAVI_CTs_and_ECGs_All>"
  csv_base_dir:                 "<path/to/demographics.csv>"
  ct_feature_extractor_ckpt:    "<path/to/pretrained_ct_swin.pt>"
  ecg_feature_extractor_ckpt:   "<path/to/pretrained_ecg_transformer.pt>"
  ecg_finetuned_ckpt:           "<path/to/mimic_iv_ecg_finetuned.pt>"
  ckpt_federated:               "<path/to/final_model_FED.pt>"
  ckpt_munich:                  "<path/to/final_model_MUE.pt>"
  ckpt_gottingen:               "<path/to/final_model_GOE.pt>"
```

| Key | What it is |
|---|---|
| `dataset_path` | Root of the **TAVI CT and ECG (All)** dataset. Expects one folder per patient, named by Patient ID, each containing the subfolders `aortic_root_roi`, `aortic_root_seg`, `heart_roi`, `heart_seg`, and `pre_ecg` with the corresponding `.nii` (NIfTI) files. |
| `csv_base_dir` | CSV with per-patient demographics (age, sex, etc.), keyed by Patient ID. |
| `ecg_fm_cfg_path` | Optional path override for the shared ECG-FM encoder configuration. The diagnostic head size is taken from the configured `ecg_classes`; FLOTO ignores legacy checkpoint projection heads and loads encoder weights only. When omitted, the bundled `ecg_fm.yaml` is used. |
| `preprocess_values` | Optional path override for demographic preprocessing statistics. When omitted, the bundled `ft_preprocess_values.yaml` is used. |
| `wav2vec2_cfg_path` | Optional path override for the ECG wav2vec2 encoder configuration. When omitted, the bundled `wav2vec2.yaml` is used. |
| `ecg_finetuned_ckpt` | ECG-FM checkpoint fine-tuned on MIMIC-IV-ECG. Publicly available on [Hugging Face](https://huggingface.co/wanglab/ecg-fm/tree/main) download: mimic_iv_ecg_finetuned. |
| `ckpt_federated` / `ckpt_munich` / `ckpt_gottingen` | Trained FLOTO model checkpoints |
| `visualization.ct.max_3d_dimension` | Maximum CT volume dimension used by the interactive 3D renderer. The original resolution is retained for 2D slices. Lower values improve notebook and integrated-GPU performance; the default is `192`. |
| `explainability.modality_shapley` | GUI modality contributions use exact Shapley values over all 16 present/missing coalitions. Missing modalities use the model's learned missing tokens, so no population background dataset is needed. |
| `explainability.occlusion.ct` | CT detail map settings. Defaults to overlapping `16×16×16` patches with stride `8`, replaced by locally blurred CT values. |
| `explainability.occlusion.ecg` | ECG detail map settings. Defaults to per-lead 200 ms windows with 100 ms stride at 500 Hz, replaced by zero. |
| `explainability.occlusion.demographics` | Demographic detail settings. Each normalized feature is replaced by normalized zero. |

## Usage

### GUI

```bash
floto-gui
# Equivalent when the package is installed:
python -m floto_gui
```

Press **F11** to enter or leave fullscreen mode. Press **Escape** to leave
fullscreen. These Qt shortcuts also work when `floto-gui` is launched from WSL
and displayed as a Windows application through WSLg.

The application is organized into three tabs:

**Overview** load a patient, select the prosthesis and model, run the FLOTO model
to get a prediction, and view exact signed per-modality Shapley contributions on
the model-logit scale. Positive contributions push the output above the
all-missing prediction; negative contributions push it below that reference. The
diagram also displays the all-missing and patient logits. Their difference equals
the sum of the four contributions, up to floating-point rounding, and a zero
patient logit is the binary decision threshold.

The Overview keeps prediction and training controls in a horizontal region below
the model diagram so that resizing primarily scales the diagram and patient data
previews. The previews remain vertically aligned with their corresponding
modality encoders. Prosthesis choices are grouped in a separate, scrollable
panel that only displays size choices for the selected prosthesis.

![FLOTO GUI](<docs/floto_gui.png>)

**ECG** view the patient's ECG, measure amplitudes and intervals, view or compute signed per-lead window-occlusion effects, or predict the diagnosis.

![ECG GUI](<docs/ecg_gui.png>)

**CT** view the CT in both 3D and 2D, view or compute signed patch-occlusion overlays on the 2D views, and measure distances.

![CT GUI](<docs/ct_gui.png>)

### Explainability

The explainability module provides command-line functions for model evaluation, SHAP, and Integrated Gradients.

Run the commands from the repository root:

```bash
floto-explain <command> [arguments]
```

Display all available explainability commands:

```bash
floto-explain --help
```

#### Evaluate a single patient

Runs the FLOTO prediction for one patient and returns the predicted class and confidence.

```bash
floto-explain patient <PATIENT_ID>
```

Example:

```bash
floto-explain patient P001
```

#### Integrated Gradients for a single patient

Computes Integrated Gradients for CT, ECG, demographics, and prosthesis/location features.

```bash
floto-explain ig <PATIENT_ID>
```

Example:

```bash
floto-explain ig P001
```

The calculated attributions and corresponding input data are saved as a NumPy `.npz` file in the `results/` directory.

#### SHAP modality importance for a single patient

Computes the SHAP importance of the four FLOTO modalities:

- CT
- ECG
- Demographics
- Prosthesis and location

```bash
floto-explain shap <PATIENT_ID>
```

Example:

```bash
floto-explain shap P001
```

#### Raw SHAP values for a single patient

Computes SHAP values for the individual inputs of all modalities.

```bash
floto-explain shap-raw <PATIENT_ID>
```

Example:

```bash
floto-explain shap-raw P001
```

#### Demographic SHAP values on the test set

Computes SHAP values for the demographic features of all patients in the test set.

```bash
floto-explain shap-demo
```

#### SHAP modality importance on the test set

Computes the mean SHAP importance of CT, ECG, demographics, and prosthesis/location over the complete test set.

```bash
floto-explain shap-testset
```

#### SHAP analysis for missing modalities

Compares SHAP modality importance for patients with different available modalities, such as CT only, ECG only, both modalities, or neither modality.

```bash
floto-explain shap-missing
```

#### Evaluate the standard test set

Runs the FLOTO model on the complete test split and calculates TP, TN, FP, and FN.

```bash
floto-explain evaluate-testset
```

#### Evaluate patients by available modalities

Evaluates the model separately for patients with:

- CT and ECG
- CT only
- ECG only
- neither CT nor ECG

```bash
floto-explain evaluate-missing
```

### Explainability results

Generated explanations and evaluation results are saved in the `results/` directory. Large attribution arrays such as Integrated Gradients and SHAP values are saved as `.npz` files, while tabular evaluation results are saved as `.csv` files.

## Development

Install the development dependencies once in the active virtual environment:

```bash
python -m pip install -e ".[dev]"
```

Python 3.12 requires `transformers>=4.41` so that pip can use a prebuilt
`tokenizers` wheel. The project pins a compatible release; a Rust compiler is
not required. If an older dependency resolution was cached, update the build
tools and retry:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
```

Run the same checks before submitting a change:

```bash
ruff format --check src tests
ruff check src tests
mypy src/floto_gui
pytest
```

Keep domain and service code independent from Qt where possible. Construct shared
resources in `floto_gui.main`, inject them into consumers, and avoid module-level
model or dataset instances. Add implementation code to the focused modules;
compatibility facades should contain exports only.

No additional runtime package was needed for the current refactor. The development
extra includes `pytest-qt`, which provides the `qtbot` fixture used by the GUI tests.
The NumPy and SHAP ranges are intentionally kept compatible with `ecg-transform`
on Python 3.12; avoid downgrading SHAP to 0.46.

## Acknowledgement

We thank Lucia Durban for her valuable support with this application.
