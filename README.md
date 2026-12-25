<h1 align="center">PETNet</h1>

<p align="center">
  <strong>Prediction-Enhanced Temporal Network for Online Temporal Action Localization</strong>
</p>

<p align="center">
  <a href="#architecture">Model</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Train</a> ·
  <a href="#online-prediction">Predict</a>
</p>

PETNet identifies actions and their **start and end times** in a stream of
video features. It uses only the observations available so far and never
revises a submitted prediction.

This repository provides the **THUMOS’14** training and inference code.
The paper reports results on four benchmarks.

## Architecture

<p align="center">
  <a href="assets/architecture.svg"><img src="assets/architecture.svg" width="100%" alt="PETNet architecture. Long-term history and recent features guide anchor predictions. CABR refines the boundaries before online submission. The lower branch provides training supervision."></a>
</p>

Panels **(a)–(c)** show how PETNet uses past observations to locate actions
and refine their boundaries. Panel **(d)** provides extra supervision during training.

<details>
<summary><strong>How PETNet processes a stream</strong></summary>

- **(a) Temporal memory.** A Transformer compresses the preceding 256 feature
  steps into 16 history tokens. A three-layer Mamba-2 encoder processes the
  most recent 64 steps.
- **(b) History-guided localization.** Six anchor queries attend to the recent
  sequence. History-guided anchor enhancement (HGAE) uses cross-attention
  and a feed-forward network to add historical context to each anchor.
- **(c) Boundary refinement.** Causal asymmetric boundary refinement (CABR)
  adjusts the start and end of each proposal with separate heads. Online
  suppression filters duplicate predictions before submission.
- **(d) Conditional state prediction (CSP).** During training, CSP uses the
  history tokens and a separate encoding of the first 48 recent steps to
  predict action states for the remaining 16. Deployment weights omit CSP.

</details>

## Results

Each score averages mAP over five temporal IoU thresholds. The curves show
mAP at each threshold, from **0.3 to 0.7** for THUMOS’14 and MUSES and
**0.1 to 0.5** for EGTEA and EK-100.

<p align="center">
  <img src="assets/thumos-muses.svg" width="380" alt="Average mAP for THUMOS’14 51.8% and MUSES 15.2% at tIoU 0.3–0.7">
  <img src="assets/egtea-ek100.svg" width="380" alt="Average mAP for EGTEA 25.2% and EK-100 15.5% at tIoU 0.1–0.5">
</p>

<details>
<summary><strong>View mAP at each tIoU threshold</strong></summary>

**THUMOS’14 and MUSES** · test sets · mAP in %

| Dataset | Features | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | Avg. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| THUMOS’14 | TSN · RGB + flow | 67.9 | 63.8 | 55.3 | 43.2 | 28.9 | **51.8** |
| MUSES | I3D · RGB | 23.8 | 19.7 | 15.2 | 11.1 | 6.3 | **15.2** |

**EGTEA and EPIC-KITCHENS-100** · mAP in %

| Dataset | Features | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | Avg. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EGTEA | I3D · RGB + flow | 29.8 | 28.4 | 25.9 | 23.0 | 19.0 | **25.2** |
| EK-100 | SlowFast | 17.9 | 17.0 | 16.1 | 14.2 | 12.3 | **15.5** |

EGTEA scores are averaged over four splits. EK-100 scores measure verb
localization on the official validation split.

</details>

<details>
<summary><strong>THUMOS’14 component ablations and inference cost</strong></summary>

The baseline disables all three components. Each row lists the components
enabled in that experiment. Both columns report mAP in percent.

| Components | tIoU 0.7 | Avg. |
| :--- | ---: | ---: |
| Baseline | 25.2 | 50.4 |
| HGAE | 27.5 | 50.3 |
| CSP | 26.9 | 50.6 |
| CABR | 27.8 | 51.3 |
| CSP + CABR | 27.6 | 51.2 |
| HGAE + CABR | 27.9 | 50.6 |
| HGAE + CSP | 27.2 | 51.1 |
| **HGAE + CSP + CABR** | **28.9** | **51.8** |

HGAE enhances the anchors with history. CSP adds a training objective.
CABR refines the action boundaries.

The deployed detector and CABR have **133.56 M parameters**. With a batch
size of one on an RTX 4090 D, PETNet averaged **27.82 ms per feature step**
over 768 updates from six videos. Timing includes input transfer, detection,
refinement and online suppression. It excludes TSN feature extraction.

</details>

**Evaluation protocol.** We used test-set mAP to select checkpoints on
THUMOS’14 and MUSES and to tune the auxiliary loss weight on THUMOS’14.
This can inflate the reported scores. The [training scripts](#training) in
this repository save the final epoch without reading an evaluation split.

## Quick start

### CPU check

From the repository root, run the following commands in a fresh Python 3.10+
environment. These checks use synthetic features and require no dataset or GPU.

```bash
python -m pip install "numpy>=1.26" "torch>=2.7"
python -m unittest discover -s tests -v
```

The tests cover window boundaries, prefix isolation, loss gradients, parameter
counts, refinement and online suppression. The native comparison runs only
when both CUDA and Mamba-2 are available.

### GPU setup

Use Linux with a compatible NVIDIA driver, CUDA toolkit and CUDA-enabled
PyTorch. The research configuration used PyTorch 2.7.0 with CUDA 12.6.
Install the CUDA build of PyTorch first. Then install the two native extensions
in the same environment.

```bash
python -m pip install packaging ninja wheel setuptools
python -m pip install --no-build-isolation -r requirements.txt
python -m unittest discover -s tests -v
```

The default model uses the official Mamba-2 mixer. The explicit
`--reference` inference option uses a PyTorch implementation of the same
single-group state-space operation for CPU checks. Do not use that option for
GPU speed comparisons.

### Feature inputs

Prepare one UTF-8 JSON manifest per split and one NumPy file per video.
For video ID `clip_001`, save `data/features/clip_001.npy` as a float32 matrix of
shape `[T, 4096]`. Concatenate the 2048 RGB channels and 2048 flow channels in
that order. Use chronological, uniformly sampled TSN features. Raw video
decoding and feature extraction are outside this repository.

<details>
<summary><strong>Example JSON manifest with synthetic class names</strong></summary>

```json
{
  "labels": [
    "c00", "c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09",
    "c10", "c11", "c12", "c13", "c14", "c15", "c16", "c17", "c18", "c19"
  ],
  "database": {
    "clip_001": {
      "duration": 12.8,
      "annotations": [{"label": "c04", "segment": [3.1, 6.7]}]
    }
  }
}
```

</details>

Replace the example labels with the same 20 sorted foreground labels in every
split. PETNet appends background internally. Use seconds for all timestamps.
For training, include annotations for each video, using an empty array for
a fully annotated video with no actions. Inference accepts unlabeled videos.
The manifest defines the split. Only include training videos in the training
manifest.

## Training

Complete the [GPU setup](#gpu-setup) and prepare the [feature inputs](#feature-inputs)
before training. Run the two stages in order.

```bash
# 1. Train the detector
python train.py detector \
  --manifest data/train.json --features data/features \
  --output weights/detector.pt

# 2. Freeze the detector and train CABR
python train.py cabr \
  --manifest data/train.json --features data/features \
  --detector weights/detector.pt --output weights/cabr.pt
```

The detector uses Adam with an initial learning rate of 0.0001, an effective
batch size of 128 and a CSP coefficient of 0.20. The second stage freezes this
detector, generates training proposals, and fits CABR with a Gaussian width of
0.15 and a learning rate of 0.0003. Temporary projection and candidate files
are created beside the CABR output and removed at the end of the run.

Both commands default to 10 epochs. Use `--epochs` to set a different
duration for either stage. Each command writes one final checkpoint and
refuses to overwrite an existing file. The final checkpoints can differ from
those selected in the [paper experiments](#results). For new comparisons,
choose settings on a separate validation split and freeze the configuration
before evaluation.

## Online prediction

```bash
python predict.py \
  --manifest data/test.json --features data/features \
  --detector weights/detector.pt --cabr weights/cabr.pt \
  --output outputs/predictions.json
```

The output maps each video ID under `results` to a list of detections.
Each detection contains a class `label`, a `score`, a `segment` in seconds
and a submission time `gentime`. Step `t` has time `t * duration / T`.
Prediction uses each video's feature timeline to convert units. All model
inputs are restricted to steps through `t`. For an application with a known
sampling interval, pass that interval directly to `petnet.online.stream`.

The prediction command expects the paired detector and CABR checkpoints
written by these scripts. It checks class order and uses PyTorch's
weights-only loader. No pretrained weights, benchmark evaluator or dataset
files are distributed here.

## Code map

| File | Purpose |
| --- | --- |
| [`train.py`](train.py) | Two-stage training entry point |
| [`predict.py`](predict.py) | Online prediction entry point |
| [`petnet/model.py`](petnet/model.py) | Windows, history compression, anchor fusion, CSP and detector loss |
| [`petnet/encoder.py`](petnet/encoder.py) | Mamba-2 short-term encoder |
| [`petnet/cabr.py`](petnet/cabr.py) | Boundary refinement and its training objective |
| [`petnet/data.py`](petnet/data.py) | Feature loading, anchor labels and boundary targets |
| [`petnet/online.py`](petnet/online.py) | Proposal decoding, refinement and online suppression |

## Acknowledgments

- [OAT-OSN](https://github.com/YHKimGithub/OAT-OSN) by Kim, Kang and Kim
  provides the sliding-window anchor formulation, assignment and decoding conventions.
- [Mamba](https://github.com/state-spaces/mamba/tree/v2.2.6.post3)
  provides the native Mamba-2 mixer. The CPU check uses the state-space
  duality formulation of Dao and Gu.
- [MATR](https://github.com/skhcjh231/MATR_codebase/blob/ba05a98d451b3541c1a5377026f17dc1102fa217/util/utils.py)
  informs the online suppression order. We retain the OAT overlap convention
  with a minimum denominator of one second.

Obtain datasets and dependencies from their respective providers.
