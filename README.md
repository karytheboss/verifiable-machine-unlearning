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

The first Colab deliverable is a metadata-only artist-label audit. It reads the
WikiArt parquet `artist` column, writes only a JSON count report, and must finish
before the team confirms the final artist list or downloads subset images.

## Current status

Phase 1 foundation: domain rules, database schema, audit integrity, CPU stubs,
SQLite-backed reviewed promotion, optional MLflow integration, and tests. No
WikiArt images or model checkpoints are stored in this repository.
