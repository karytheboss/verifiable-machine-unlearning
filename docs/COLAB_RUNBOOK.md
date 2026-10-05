# Colab Runbook

This is the Phase 1 runbook skeleton. Commands and pinned GPU dependencies will
be finalized with the corresponding scripts so the document never advertises
untested commands.

## Planned order

1. Run [`notebooks/00_wikiart_label_audit.ipynb`](../notebooks/00_wikiart_label_audit.ipynb)
   and save the count report to Drive.
2. The audited final set is Vincent van Gogh, Pierre-Auguste Renoir, Claude Monet,
   Salvador Dali, Pablo Picasso, Marc Chagall, Henri Matisse, Camille Pissarro,
   Rembrandt, and Paul Cezanne. FULL-reference scenarios are Van Gogh, Monet,
   and Dali.
3. Run [`notebooks/01_wikiart_subset_build.ipynb`](../notebooks/01_wikiart_subset_build.ipynb).
   It streams parquet shards, writes only the selected 384px images to
   `MyDrive/verifiable-unlearning/data/wikiart_subset_v1`, and creates a
   content-hashed manifest plus `wikiart_curated_subset.zip`. If Colab
   disconnects, rerun the setup in a fresh runtime and rerun its build cell;
   the command's `--resume` state on Drive prevents already-selected images
   from being selected again.
4. Train ORIGINAL and save only the LoRA adapter, config, logs, and hashes.
5. Train the three references independently on separate Colab accounts.
6. Run UCE from merged ORIGINAL weights, checkpointing after every revoked set.
7. Generate deterministic evaluation shards and collect denoising losses.
8. Download small evidence artifacts for local metric aggregation.
9. Start the LIVE Streamlit demo and tunnel for a bounded presentation session.

## Private repository access

The notebooks clone this private repository. Before running a notebook, create a
fine-grained GitHub personal access token that has **Contents: Read** access only
to `karytheboss/verifiable-machine-unlearning`. Store it in Colab's Secrets panel
under the name `GITHUB_TOKEN`, enable notebook access for that secret, and never
paste it into a notebook cell, source file, or chat message.

## Rules for every GPU notebook

- Mount Drive for durable inputs, checkpoints, and outputs.
- Copy active data to `/content` before training or inference.
- Start with a short throughput and peak-VRAM benchmark.
- Use fp16 autocast, fp32 LoRA weights, GradScaler, gradient checkpointing,
  batch size one, gradient accumulation, and SDPA or xformers.
- Cache VAE latents and text embeddings to local disk, not system RAM.
- Reserve shutdown time and never plan a run longer than 60 minutes.
- Write resumable state frequently and support the script's `--resume` option.
- Copy final small artifacts and manifests back to Drive and `results/`.
- Never commit checkpoints, source images, or raw generated corpora.

## Tracking

Set `mlflow_enabled: true` only in Colab after installing the pinned tracking
extra. Every run must log its dataset/config hashes, source revision, seed,
benchmark throughput, peak VRAM, checkpoint/resume location, and artifact
hashes. CPU development intentionally leaves this disabled.
