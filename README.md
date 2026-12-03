# SD Particle Sliders

**Memory (calculated):** retired current scaffold: **0 GPU /2 GiB RAM**. Historical SD1.5 512² sampling reference only: **8 GiB VRAM /12 GiB RAM**; no current native trainer. See [MEMORY.md](MEMORY.md) for the complete budgets and assumptions.





Retired Stable Diffusion integration scaffold. There is no native trainer,
adapter package, model release or deployed application on the default branch.

Mikkel retired the SD1.5 extraction in favor of H3/MiniMax on
[PR 1](https://github.com/HyperGAN/sd-particle-sliders/pull/1#issuecomment-6549702979).
The closed implementation branch and its artifacts retain their original source
and dependency identities. The separate unified-training-command branch also
remains independent of this scaffold.

## Current shared-core bootstrap

For shared API inspection, use a new **Python 3.11 or newer** environment with
the immutable core source in [requirements-core.txt](requirements-core.txt):

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu'
python -m pip install -r requirements-core.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/check_core.py
python -m pip check
```

Core 0.16.0 requires official `particlegan==0.16.0` and Torch `>=2.13,<3`.
The CPU check verifies the pinned core install and ParticleGAN source
manifest for `release-0.16.0`, confirms the stock Unified v17 recipe, and
imports the shared engine, CLI, and CFP, CLABS and PSR APIs.
[Compatibility contract](https://github.com/HyperGAN/particle-sliders/blob/317e0c1c1a234db5d440ab3fad97f50b62e0a04b/packages/particle-sliders-core/COMPATIBILITY.md)

## Experimental SD1.5 replay

The opt-in research entry compares stock OFF, adaptive A-PSR and a time-constant
control at matched native coefficient dose. It takes caller-supplied stock DDIM
inputs, qualified RAW probes and an explicit strength. A guarded zero-edit
comparison matched archived stock outputs. Held-out effect measurements for a
fitted nonzero schedule are pending. [Replay requirements and usage](docs/sd15-replay.md)
