# Probability Mass Redistribution Theory of Generative Models

Welcome to the repository of **"Probability Mass Redistribution Theory of Generative Models."**

This repository contains the implementation and analysis codes developed for studying the probability mass redistribution dynamics of generative models, with a particular focus on molecular conformational sampling using Trp-cage data.

## Repository Structure

The repository is organized into the following directories:

### 1. `Data/`
Contains the Trp-cage molecular conformational data used for training the generative models.

- `10_DATA_TRPCAGE.npy` – Training dataset.

### 2. `DTM/`
Contains the implementation of the **Difference Transition Matching (DTM)** framework.

- `DTM.py` – Implementation of the DTM model.
- `inference_batched.py` – Batched inference script for generating trajectories using a trained DTM model.

### 3. `GM/`
Contains the implementation of the **Generator Matching (GM)** framework.

- `generator_matching.py` – Implementation of the generator matching model.
- `sample.py` – Sampling script for generating trajectories using a trained GM model.

### 4. `Analysis/`
Contains the scripts and notebooks used to investigate the probability mass redistribution dynamics and related theoretical quantities.

- `analyse_score.py` – Performs velocity-score interaction analysis.
- `get_velocities.py` – Computes velocities from generative model trajectories.
- `trajectory_analysis.py` – Implements the jump-theory-based analysis of probability mass redistribution.
- `plot_neatly.ipynb` – Generates plots of KL divergence, activity, and probability mass redistribution-related quantities.
- `velocity_score_analysis.ipynb` – Visualizes and analyzes velocity-score interaction quantities.

## DDPM and Rectified Flow Implementations

The Denoising Diffusion Probabilistic Model (DDPM) and Rectified Flow (RF) implementations used in this project were developed and utilized in our previous works.

Their source codes are available in the following repositories:

- **Diffusion and Flow Sampling Dynamics:** https://github.com/nagesh123-geek/Diffusion_Flow_sampling_dynamics
- **Generative Flow Paths:** https://github.com/nagesh123-geek/Generative-Flow-Path

To avoid code duplication, the DDPM and RF implementations are not included in the present repository. Please refer to the above repositories for their respective implementations.

## Overview

The repository provides the implementations and analysis tools required to investigate generative models through the perspective of probability mass redistribution, connecting trajectory dynamics, transition activity, velocity-score interactions, and jump-based theoretical descriptions.



## Citation

If you use this code or build upon this research, please cite the following publication:

```bibtex
Coming soon

```

---

## Acknowledgements

This work was conducted at the Tata Institute of Fundamental Research (TIFR), Hyderabad.
