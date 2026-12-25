# PETNet

**Prediction-Enhanced Temporal Network for Online Temporal Action Localization**

PETNet localizes action instances in a stream of pre-extracted video features.
This repository contains the core THUMOS'14 implementation, including detector
training, boundary refinement and online prediction.

## How it works

1. A Transformer compresses the preceding 256 feature steps into 16 history tokens.
   A three-layer Mamba-2 encoder processes the most recent 64 steps.
2. Six anchor queries attend to the recent sequence. Cross-attention and a
   feed-forward network inject history into each proposal.
3. During detector training, conditional state prediction (CSP) uses the history
   tokens and a separate pass over the first 48 recent steps to predict action
   states for the final 16 steps. CSP is omitted from deployment weights.
4. Causal asymmetric boundary refinement (CABR) uses separate start and end
   heads. Online suppression commits detections without revising past outputs.

## Quick check

Use Python 3.10 or newer and a fresh environment. Run commands from the
repository root. The CPU checks require only NumPy and PyTorch.

```bash
python -m pip install "numpy>=1.26" "torch>=2.7"
python -m unittest discover -s tests -v
```

The tests use synthetic features. They cover window boundaries, prefix isolation,
loss gradients, parameter counts, refinement and online suppression. The native
comparison runs only when both CUDA and Mamba-2 are available.

## Native training setup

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

## Feature inputs

Prepare one UTF-8 JSON manifest per split and one NumPy file per video.
For video ID `clip_001`, save `features/clip_001.npy` as a float32 matrix of
shape `[T, 4096]`. Concatenate the 2048 RGB channels and 2048 flow channels in
that order. Use chronological, uniformly sampled TSN features. Raw video
decoding and feature extraction are outside this repository.

Example manifest with synthetic class names:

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

Replace the example labels with the same 20 sorted foreground labels in every
split. PETNet appends background internally. Use seconds for all timestamps.
For training, include annotations for each video, using an empty array for
a fully annotated video with no actions. Inference accepts unlabeled videos.
The manifest defines the split. Only include training videos in the training
manifest.

## Train the two stages

```bash
python train.py detector --manifest data/train.json --features data/features --output weights/detector.pt
python train.py cabr --manifest data/train.json --features data/features --detector weights/detector.pt --output weights/cabr.pt
```

The detector uses Adam with an initial learning rate of 0.0001, an effective
batch size of 128 and a CSP coefficient of 0.20. The second stage freezes this
detector, generates training proposals, and fits CABR with a Gaussian width of
0.15 and a learning rate of 0.0003. Temporary projection and candidate files
are created beside the CABR output and removed at the end of the run.

Both commands default to 10 epochs. Use `--epochs` to set a different
duration for either stage. Each command writes one final checkpoint and
refuses to overwrite an existing file. This streamlined training loop uses
fixed durations and never reads an evaluation split. Earlier experiments
used test-set mAP for checkpoint and auxiliary-weight selection. These scripts
do not reproduce that selection procedure or guarantee the same scores.
For new comparisons, choose settings on a separate validation split and
freeze the configuration before evaluation.

## Online prediction

```bash
python predict.py --manifest data/test.json --features data/features --detector weights/detector.pt --cabr weights/cabr.pt --output outputs/predictions.json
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
| `petnet/model.py` | Windows, history compression, anchor fusion, CSP and detector loss |
| `petnet/encoder.py` | Mamba-2 short-term encoder |
| `petnet/cabr.py` | Boundary refinement and its training objective |
| `petnet/data.py` | Feature loading, anchor labels and boundary targets |
| `petnet/online.py` | Proposal decoding, refinement and online suppression |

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
