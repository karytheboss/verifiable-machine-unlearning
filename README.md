# Verifiable Machine Unlearning for Generative Image Models

Research prototype for tracing a simulated creator removal request through
dataset lineage, model-level concept editing, verification, human review, and
an auditable evidence record.

This project does **not** claim complete elimination of a concept and does not
make legal determinations about copyright. Creator consent and revocation are
simulated for the course demonstration. WikiArt data is used only for research
and non-commercial experimentation.

The local development path is CPU-only. Heavy diffusion training, UCE editing,
and image generation will run through resumable Google Colab notebooks.

The WikiArt metadata audit and 1,200-image curated subset have completed on
Colab. The subset is stored in the team's Drive, not in this repository.

## Current status

Phase 1 foundation is CPU-tested. The next GPU stage is the balanced ORIGINAL
LoRA run in [`notebooks/03_train_original_lora.ipynb`](notebooks/03_train_original_lora.ipynb).
The earlier trainer read only the first 700 artist-grouped manifest rows and
must not be used as the ten-artist ORIGINAL. No WikiArt images or model
checkpoints are stored in this repository.
