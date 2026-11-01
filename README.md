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
and token audit are in the repository. The user reported 700/700 Van Gogh
training iterations at 2.233 GiB peak VRAM. Its eight-image style pilot
completed on Colab, but the first-seed screenshots are inconclusive for style
learning. The [CPU pilot diagnostics](notebooks/21_modular_style_pilot_metrics_cpu.ipynb)
reported only small style-signal gains
over BASE at two seeds per mode. The next bounded gate is a duration-only
[Van Gogh continuation](notebooks/22_extend_modular_van_gogh.ipynb) before
any parallel artist training. No modular revocation has been verified.
The user has now reported that continuation complete at 2400/2400 iterations;
its style quality remains to be compared on the frozen pilot prompts and seeds
in [notebook 23](notebooks/23_extended_modular_style_pilot.ipynb).
Its first-seed grid has been reviewed visually; the next gate is the
[paired CPU comparison](notebooks/24_compare_modular_style_pilots_cpu.ipynb)
before training the other artists.
