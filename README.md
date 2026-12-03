<h1 align="center">Towards Real-Time Full-Waveform LiDAR Transformers via Intensity-Guided Token Reduction and Physics-Aware Augmentation</h1>

<p align="center">
  <strong>Kotaro Oishi<sup>*</sup></strong>,
  <a href="https://ike-kazu.github.io/kazuma-ikeda.github.io/">Kazuma Ikeda</a><sup>*</sup>,
  <a href="https://ryhara.github.io/">Ryosei Hara</a>,
  <strong>Ryo Yoshida</strong>,
  <a href="https://isogawa.ics.keio.ac.jp/">Mariko Isogawa</a><sup>†</sup>,
  <a href="https://sites.google.com/keio.jp/keio-csg/home">Kentaro Yoshioka</a><sup>†</sup>
</p>

<p align="center">
  Keio University<br>
  <strong>NeurIPS 2026</strong><br>
  <sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Co-corresponding authors
</p>

<p align="center">
  <a href='https://keio-csg.github.io/FWL-ToPM/'><img src='https://img.shields.io/badge/Project-Page-blue'></a>
  <a href='https://arxiv.org/abs/2611.07613'><img src='https://img.shields.io/badge/Paper-arXiv-red'></a>
  <a href='https://huggingface.co/datasets/keio-csg/FWL-ToPM-OOD'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-yellow'></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="FWL-ToPM overview" width="100%">
</p>

This repository contains the official implementation of **[FWL-ToPM](https://keio-csg.github.io/FWL-ToPM/)**.

## Installation

Install [uv](https://docs.astral.sh/uv/) and Python 3.12.11, then run from the repository root:

```bash
uv sync
```

On Linux, `uv` installs the PyTorch CUDA 12.1 build. On Windows and macOS, it installs the CPU build.

## Dataset

Dataset files and checkpoints are not included. Arrange the data like the [Ghost-FWL dataset](https://github.com/Keio-CSG/Ghost-FWL/blob/main/docs/README_dataset.md), with voxel and annotation files in separate directories:

```text
data/ghost_dataset/<scene>/
├── data/
│   └── hist001/                              # *_voxel.b2
└── annotation_v1_expand/
    └── hist001/                              # *_annotation_voxel.b2
```

In the YAML files under `configs/`, set the voxel and annotation directory lists in matching order. Each path must point directly to a directory containing the `.b2` files; the loader does not search subdirectories. Voxel and annotation filenames must share the same frame name, for example `frame_0001_voxel.b2` and `frame_0001_annotation_voxel.b2`. Paths may be absolute or relative to the repository root. For example:

```yaml
train_voxel_dirs:
  - data/ghost_dataset/<scene>/data/hist001
train_annotation_dirs:
  - data/ghost_dataset/<scene>/annotation_v1_expand/hist001
```

Use the corresponding `valid_*_dirs` and `test_*_dirs` fields for validation and evaluation data.

### OOD Test Set

[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-OOD%20Test%20Set-yellow)](https://huggingface.co/datasets/keio-csg/FWL-ToPM-OOD)

The out-of-distribution test set used in the paper is on the Hugging Face Hub: [keio-csg/FWL-ToPM-OOD](https://huggingface.co/datasets/keio-csg/FWL-ToPM-OOD). It has 500 full-waveform LiDAR frames from 10 viewpoints, recorded at a location separate from [Ghost-FWL](https://keio-csg.github.io/Ghost-FWL/) with the same sensor and labels (noise / object / glass / ghost). Access is gated (CC BY-NC 4.0): accept the terms on the dataset page, then `hf auth login`.

The dataset is distributed in the same WebDataset format as [ryhara/Ghost-FWL](https://huggingface.co/datasets/ryhara/Ghost-FWL), which the [Ghost-FWL loaders](https://github.com/Keio-CSG/Ghost-FWL) support. This FWL-ToPM implementation does not read Hugging Face or WebDataset inputs directly: it loads Blosc2 `.b2` arrays from files named `*_voxel.b2` and `*_annotation_voxel.b2`. After downloading, extract or convert the dataset into matching `.b2` file pairs and arrange them in the directory structure above before using them with this code.

```python
from huggingface_hub import snapshot_download

path = snapshot_download("keio-csg/FWL-ToPM-OOD", repo_type="dataset")
```

This downloads the Hugging Face repository files; it does not convert them to the `.b2` files required by the FWL-ToPM data loader.

## Run the code

### Training (`scripts/run_train.py`)

Fill `train_voxel_dirs`, `train_annotation_dirs`, `valid_voxel_dirs`, and `valid_annotation_dirs` in `configs/train.yaml`, then run:

```bash
uv run python scripts/run_train.py --config configs/train.yaml
```

Training checkpoints are saved under `outputs/checkpoints/` by default.

### Evaluation (`scripts/run_test.py`)

Fill `test_voxel_dirs` and `test_annotation_dirs` in `configs/test.yaml`, and set `checkpoint_path` to the trained checkpoint. Run:

```bash
uv run python scripts/run_test.py --config configs/test.yaml
```

The script reports peak-position precision, recall, and F1 for each class, plus F1-mean.

### Full-frame FPS (`scripts/benchmark_fwltopm_fps.py`)

Set `checkpoint_path` in `configs/test.yaml` to measure the trained model. The benchmark uses the first sorted voxel frame found in `test_voxel_dirs`; if `checkpoint_path` is blank, it uses randomly initialized weights.

```bash
uv run python scripts/benchmark_fwltopm_fps.py --config configs/test.yaml
```

## Related Work

The [Ghost-FWL: A Large-Scale Full-Waveform LiDAR Dataset for Ghost Detection and Removal](https://keio-csg.github.io/Ghost-FWL/) paper introduces a large-scale annotated mobile full-waveform LiDAR dataset for ghost detection and removal.

## Citation

```bibtex
@inproceedings{oishi2026fwltopm,
  author    = {Oishi, Kotaro and Ikeda, Kazuma and Hara, Ryosei and Yoshida, Ryo and Isogawa, Mariko and Yoshioka, Kentaro},
  title     = {Towards Real-Time Full-Waveform LiDAR Transformers via Intensity-Guided Token Reduction and Physics-Aware Augmentation},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Contact

If you have any questions, please post an [Issue](https://github.com/Keio-CSG/FWL-ToPM/issues) and mention @Kotaro0014-k and @ike-kazu.
