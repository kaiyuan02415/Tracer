# [ICLR 2027] Your Unlearning Gives You Away: Identifying Erased Concepts in Diffusion Models

<p align="center">
  <a href="https://arxiv.org/abs/2610.05601"><img src="https://img.shields.io/badge/arXiv-2610.05601-b31b1b.svg" alt="arXiv"></a>
  <a href="#"><img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10"></a>
  <a href="#"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

> **Your Unlearning Gives You Away: Identifying Erased Concepts in Diffusion Models**
>
> [Kaiyuan Deng](mailto:kaiyuan0415@arizona.edu)<sup>1</sup>, Yuchen Li<sup>2</sup>, Yang Xiao<sup>3</sup>, Bo Hui<sup>3</sup>, Geng Yuan<sup>4</sup>, Xiaolong Ma<sup>1</sup>
>
> <sup>1</sup>The University of Arizona, <sup>2</sup>Peking University, <sup>3</sup>The University of Tulsa, <sup>4</sup>University of Georgia

---

## Introduction

Existing attacks on unlearned diffusion models assume the erased concepts are **known in advance** and focus on recovering them. In practice, model providers may not disclose what they have removed, and even with access to the original base model an adversary may still lack a clear target. We ask two critical but overlooked questions: *which concepts have been erased from the model, and how many have been erased in total?* We present **TRACER** (Tracing Concepts Erased by Unlearning), which answers both **without prior knowledge of the erasure targets or the unlearning algorithm, and without generating a single image**. TRACER turns weight differences into **erasure footprints** via lightweight spectral analysis and a few probe words, identifies erased concepts with a **footprint coverage** objective that guides sequential discovery over large candidate vocabularies, and estimates their number from a **sharp decline in candidate confidence**, with no labeled calibration data. Across text-to-image and text-to-video backbones and diverse unlearning methods, TRACER identifies erased concepts in **seconds**, achieving **150–137,000×** and **133–20,000×** speedups over MIA and brute-force search on image and video models, respectively, with substantially higher identification accuracy.

<p align="center">
  <img src="imgs/teaser.png" width="95%">
</p>
<p align="center"><em>(a) Existing unlearning attacks assume known targets. (b) Adapted MIA and brute-force search are costly and cannot determine the target count or separate targets from affected non-targets. (c) TRACER identifies erased concepts and their number in seconds, with no target knowledge, algorithm knowledge, or image generation (paper Figure 1).</em></p>

<p align="center">
  <img src="imgs/pipeline.png" width="95%">
</p>
<p align="center"><em>Overview of TRACER. (a) Erasure footprint assembly: imprints are grouped by their probed input representations, and spectrally reweighted Gram matrices are fused into per-group footprints. (b) Candidate encoding in each group's input space. (c) Unlearned concept disclosure: TRACER iteratively selects the concept that best explains the remaining footprint energy, and a confidence drop determines the set size (paper Figure 2).</em></p>

---

## Installation

### Prerequisites

- [Anaconda](https://www.anaconda.com/download)
- NVIDIA GPU with CUDA 12.4 (or above) support — a single RTX A6000 is used in the paper

### Setup

```bash
# Clone the repository
git clone https://github.com/kaiyuan02415/Tracer.git
cd Tracer

# Create conda environment
conda create -n tracer python=3.10 -y
conda activate tracer

# Install PyTorch (CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# Install remaining dependencies
pip install -r requirements.txt
```

Base models are downloaded from the HuggingFace Hub on first use.

### Verify

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## Usage

One command, one checkpoint directory in, the recovered concepts and their count out:

```bash
python tracer/tracer.py \
    --arch sd --model_id stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --ckpt_dir checkpoints/UCE/imagenet1k-K10 \
    --vocab dataset/vocab/imagenet1k_1000.json
```

```
[sd] 10 ckpts | 32 imprints | 1 group(s)
[sd] encoded 1000 candidates in 7.4s
  uce-G10a-N10   n^=10   0.38s  ['beaver', 'mobile home', 'fox squirrel', ...]
```

Pass `--groups_csv` to also score against ground truth; the attack itself never reads it.
Other backbones need nothing but `--arch` and `--model_id`:

```bash
python tracer/tracer.py --arch flux      --model_id black-forest-labs/FLUX.1-schnell  ...
python tracer/tracer.py --arch sd3       --model_id stabilityai/stable-diffusion-3-medium-diffusers ...
python tracer/tracer.py --arch cogvideox --model_id THUDM/CogVideoX-5b ...
python tracer/tracer.py --arch wan       --model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers ...
```

| Flag | |
|---|---|
| `--templates art` | artist vocabulary needs art phrasings; `"a photo of a {}"` is not neutral for a painter |
| `--internal` | the erasure touches no text-conditioned matrix (e.g. ESD on FLUX): group per attention module and read internal activations instead |
| `--phrase` | Appendix A.2 — construct multiword candidates instead of ranking the vocabulary |
| `--beta --gamma --rho --offset` | the self-calibration grid; the default is the paper's 24 settings |
| `--horizon` | search horizon `J`; bounds the size reading only, not recall at a known `K` |
| `--rho 1` / `--gamma 0` / `--beta 0` / `--largest_drop_only` | ablation arms |

See [`tracer/run.sh`](tracer/run.sh) for the full set of experiment commands.

---

## Evaluation

```bash
# brute-force generation probing (Eq. 12) and the adapted MIA (Eq. 13)
python utils/baselines.py --attack bruteforce --phase score --ckpt "" --out results/bf/base.json ...
python utils/baselines.py --attack bruteforce --phase rank  --score_dir results/bf \
       --groups_csv dataset/groups/imagenet1k_K10.csv --tracer results/uce_k10.json ...
```

`--phase rank` reports recall, the collateral diagnostic, and a comparison paired per checkpoint
against a TRACER result file. Both baselines are given every advantage — identical seeded latents,
base-model samples, and credit for the better of the two ranking directions.

Released `.pt` checkpoints can be normalised first with
[`utils/convert.py`](utils/convert.py), which records the base model in the metadata.

---

## Data

`dataset/groups/*.csv` are `group_id,N,concepts`: one row per released checkpoint, listing the
concepts it jointly erased. `dataset/vocab/*.json` are candidate vocabularies.

| | |
|---|---|
| `imagenet1k_K10.csv`, `imagenet1k_ladder.csv` | the main benchmark and the `K = 1,3,5,10,20` ladder, ten disjoint groups per rung |
| `artist_single.csv`, `artist_K3.csv`, `artist_K5.csv` | artistic styles |
| `imagenet1k_1000.json` | closed vocabulary — used against the baselines, whose cost caps the pool |
| `openset_73406.json` | open vocabulary — used for ablations, where that cap does not apply |
| `artists_1734.json` | artist names |

Numbers from different vocabularies are not comparable; every table must state the pool it used.
Checkpoints must be real joint erasures — summing `K` single-concept weight differences is a
constructive control, not a multi-concept result.

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{deng2027tracer,
  title     = {Your Unlearning Gives You Away: Identifying Erased Concepts in Diffusion Models},
  author    = {Deng, Kaiyuan and Li, Yuchen and Xiao, Yang and Hui, Bo and Yuan, Geng and Ma, Xiaolong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

---

## Acknowledgements

We evaluate against the official implementations and released checkpoints of ESD, UCE, MACE, FMN,
ConceptPrune, SPEED, ScaPre, STEREO, AdvUnlearn, EraseAnything, EraseFlow, VideoEraser and others,
used without modification. The open vocabulary combines the ImageNet-1k class names with the
[GNU Aspell](https://aspell.net/) word list.

---

## License

MIT, see [`LICENSE`](LICENSE). Base models, unlearning implementations and evaluation datasets
carry their own licenses.
