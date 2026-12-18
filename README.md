<h1 align="center">
  A General Framework for Physical Field Reconstruction Based on One-Step Flow Matching
</h1>

<div align="center">
  <span>Yijing Zhou<sup>1</sup> and</span>
  <span>Jasmin Jelovica<sup>1,*</sup></span>
</div>

<div align="center">
  <sup>1</sup>The University of British Columbia
</div>

<div align="center">
  <sup>*</sup>Corresponding author
</div>

![Overview of the VAE and spatiotemporal DiT pipeline for low- to high-fidelity field reconstruction](assets/architecture.png)

*Overview of the proposed reconstruction framework.*

![Schematic flow matching trajectories from Gaussian noise and low-fidelity data to the target distribution](assets/source-distributions.png)

*Flow matching source distributions. (a) Gaussian noise. (b) The empirical distribution
of low-fidelity data, with each observation paired with its high-fidelity target.*

## Overview

In this work, we propose a general physical field reconstruction framework based on flow
matching with a spatiotemporal transformer backbone and demonstrate its applicability to
solid mechanics, fluid mechanics, and acoustics, achieving high and consistent accuracy,
strong robustness to noise, and high computational efficiency. Specifically, rather than
reconstructing each frame independently, the proposed model jointly reconstructs
multiple frames of time- or path-dependent physical fields, thereby exploiting
spatiotemporal dependencies to recover as much missing information as possible.
Meanwhile, our flow matching formulation employs a non-Gaussian source distribution to
reduce intersections among conditional trajectories, enabling one-step generation. We
further demonstrate that incorporating geometry masks substantially improves
reconstruction accuracy and enables up to 16 times super-resolution.

## Highlights

1. A general reconstruction framework is proposed for multiple disciplines, including
   solid mechanics, fluid mechanics, and acoustics. We comprehensively evaluate and
   discuss the applicability of the proposed framework across disciplines. The model
   exhibits consistently strong and robust performance across these tasks.
2. We propose a framework that replaces convolutional architectures with a
   spatiotemporal transformer and reconstructs tens of physical field frames in a single
   pass. Our experiments demonstrate that joint reconstruction outperforms the
   frame-by-frame approach for complex time- and path-dependent problems.
3. The empirical distribution of low-fidelity physical fields is used as the source
   distribution for flow matching. This design enables the model to perform
   reconstruction and denoising simultaneously in only one sampling step, substantially
   improving computational efficiency.
4. For high-factor stress field reconstruction in solid mechanics, we introduce a
   geometry mask strategy to enhance the generation process. Experimental results show
   that this approach substantially improves reconstruction accuracy.
5. We extend stress field reconstruction in solid mechanics to problems involving
   plastic behavior.
6. We employ a variational autoencoder (VAE) to reduce the computational cost of the
   main network. Transfer learning and a hybrid loss are incorporated into VAE training.
   By leveraging pretrained models, discipline-specific highly accurate VAEs can be
   fine-tuned within only a small number of epochs.

## Project structure

| Module | Purpose |
| --- | --- |
| `solid` | Reconstructs von Mises stress from coarse or noisy observations, with optional void masking. |
| `fluid` | Reconstructs vorticity from coarse or noisy observations. |
| `acoustics` | Reconstructs acoustic pressure from coarse or noisy observations. |
| `vae` | Fine-tunes single-channel autoencoders and encodes or decodes sequences with the exported models. |

In each reconstruction case, `reconstruction.py` implements the training and inference
workflows, including data preparation, checkpoint handling, and field reconstruction.

## Installation

Run these commands from the repository root to create and activate the shared
[Conda environment](environment.yml).

```sh
conda env create -f environment.yml
conda activate flowmatching-field-reconstruction
```

With the shared environment active, run `python train.py` or `python infer.py` from the
corresponding directory. Each command provides `--help`.

## Training

First, fine-tune a pretrained VAE for the target physical field and export it. Then pass
the exported VAE to the flow matching reconstruction trainer using `--vae-dir`. The
trainer freezes the VAE parameters throughout reconstruction training.

```sh
python -m vae.train --case solid --data-path stress.npy --output-dir runs/stress-vae
python -m solid.train --data-path stress.npy --vae-dir runs/stress-vae --upsampling 32 --output-dir runs/solid
```

`--upsampling 32` specifies a low-fidelity resolution of 32-by-32. For a 256-by-256
high-fidelity field, this corresponds to an eightfold increase in resolution along
each spatial axis.

VAE training retrieves the public Stable Diffusion EMA autoencoder through Diffusers if
it is absent from the local cache. It also accepts an explicit pretrained source or a
single-channel export for further fine-tuning. The export records fixed min-max bounds
computed from the supplied data sources or set explicitly with `--data-min` and
`--data-max`.

## Inference

```sh
python -m solid.infer --data-path observed_stress.npy --vae-dir runs/stress-vae --checkpoint runs/solid/last.pt --output runs/stress_reconstruction.npy
```

Reconstruction requires a pretrained discipline-specific VAE and a checkpoint for
the main reconstruction network. Inference uses one sampling step per window by
default. ST-DiT reconstructs consecutive, nonoverlapping windows of the length
recorded in the training checkpoint.
If the selected frame count is not divisible by that length, inference
warns how many frames it can reconstruct and discards the incomplete final window.
Use `--window-start` and `--frames` to select a frame range and `--steps` to change
the number of sampling steps. Framewise DiT reconstructs every selected frame and uses
`--window-size` to control how many frames are read at a time (20 by default).

Supply observations as input, or add `--degrade-input` to synthesize observations from
an original field using the checkpoint's source preprocessing settings. The VAE
inference entrypoint accepts the `encode` and `decode` operations.

## Data and model weights

The repository contains source code and dependency specifications. See the accompanying
paper for details on the datasets, pretrained reconstruction models, and fine-tuned
autoencoders.

The example data filenames refer to user-supplied files. Use the corresponding case and
data paths for `fluid` and `acoustics`. Supply scalar fields as
`[sample, frame, height, width]` arrays. Acoustic HDF5 datasets use `t0_fields/pressure`
by default. Supply the intended split explicitly.

## License

The source code is available under the [MIT License](LICENSE).
