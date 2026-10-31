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

The CPU foundation, 1,200-image WikiArt subset, balanced 10-artist ORIGINAL
LoRA, and three reference LoRAs have been built. UCE v1, frozen weak UCE v2,
and a bounded context-preservation follow-up showed visual or measured
collateral damage. None has passed the review gate or been promoted. The
research result currently demonstrates why targeted editing needs explicit
retention checks; it does not demonstrate successful unlearning. The local
REPLAY app remains a mock workflow with honest diagnostic evidence, while
LIVE arbitrary-upload inference is still unimplemented. No WikiArt images or
model checkpoints are stored in this repository.

The approved continuation in [`docs/PLAN.md`](docs/PLAN.md) adds isolated
creator LoRAs with pseudonymous style strings. The CPU adapter-set foundation
and token audit are in the repository; its first GPU gate is
[`notebooks/19_train_modular_artist.ipynb`](notebooks/19_train_modular_artist.ipynb)
for Van Gogh. The user reported 700/700 training iterations at 2.233 GiB
peak VRAM; the adapter hash and generation quality remain to be checked in
[`notebooks/20_modular_style_pilot.ipynb`](notebooks/20_modular_style_pilot.ipynb).
