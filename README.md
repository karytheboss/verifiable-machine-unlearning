# Verifiable Machine Unlearning for Generative Image Models

Research prototype for tracing a simulated creator removal request through
dataset lineage, model-level concept editing, verification, human review, and
an auditable evidence record.

This project does **not** claim complete elimination of a concept and does not
make legal determinations about copyright. Creator consent and revocation are
simulated for the course demonstration. WikiArt data is used only for research
and non-commercial experimentation.

The local development path is CPU-only. Diffusion training, UCE editing,
and image generation were run through resumable Google Colab notebooks.

For a short setup guide for group members, see
[RUNNING_INSTRUCTIONS.md](RUNNING_INSTRUCTIONS.md).

The WikiArt metadata audit and 1,200-image curated subset have completed on
Colab. The subset is stored in the team's Drive, not in this repository.

## Final prototype status

**Application update, 2 November 2026:** The entry point now connects to a
persistent request/review/audit service and a real T4 inference backend.
See [DEPLOYMENT.md](docs/DEPLOYMENT.md) and
[notebook 26](notebooks/26_final_live_demo.ipynb) to deploy with existing
weights. CPU workflow tests are available; GPU runtime acceptance remains to
be run on Colab. The experimental results below are unchanged.

The CPU governance foundation, 1,200-image curated WikiArt subset, balanced
10-artist ORIGINAL LoRA, and three reference LoRAs have been built. Frozen UCE
v2 failed retained-style and image-sanity checks. A single isolated Van Gogh
adapter was trained to 2,400 iterations; its paired BASE/700/2,400 pilot had
mixed, weak style signals at two seeds per mode. No model passed verification
or human review, and none was promoted. The remaining nine modular adapters
were outside the frozen experiment scope. LIVE arbitrary-upload inference has
since been implemented and awaits the T4 acceptance run. No WikiArt
images or model checkpoints are stored here.

The [final course-project report](docs/REPORT.md) ties claims to small
recorded artifacts. The [REPLAY interface](app/streamlit_app.py) displays
the measured diagnostics and a clearly simulated request flow. Charts for
slides are in [`results/figures`](results/figures).

## Run the CPU demonstration

Install `requirements-local.txt`, then run `streamlit run app/streamlit_app.py`.
On PowerShell, run `$env:PYTHONPATH='src'; python scripts/run_cpu_smoke.py`.
On Colab/Linux, run `PYTHONPATH=src python scripts/run_cpu_smoke.py` to exercise the simulated
revoke, review, promotion, audit, and re-grant workflow. The smoke test uses
dummy adapters and stub evaluation; it is not evidence that the diffusion
model forgot an artist. See [the three-minute demo flow](docs/REPORT.md).
