# Running the functional application

The Streamlit entry point now uses a persistent deployment registry. The old
session-only pages are retained in source history but are not navigation targets.
Requests, candidate records, review decisions, generation metadata, and the
audit hash chain survive app restarts in `data/runtime.db` locally.

## Local Windows / VS Code

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`. Submit requests, browse recorded experimental
results, reject requests, and export evidence. Actual diffusion inference and
candidate construction need the T4. The app reports this explicitly on CPU.

## Live T4 deployment

Open `notebooks/26_final_live_demo.ipynb` in Colab. Select T4, enable the
existing `GITHUB_TOKEN` secret for private repository access, then run Steps
1–3 (or Run all). Setup updates even an existing checkout, stops the previous
app process, and copies your existing ORIGINAL adapter and effective configuration
from Drive to `/content/live_original`; no training is performed. The benchmark
runs four diffusion steps, reports iterations/second and peak VRAM, and sets
the generation-step limit. Step 2 then runs six short actual generations to
check txt2img, img2img, cached edits, ORIGINAL restoration and re-grant. It
saves a resumable `acceptance.json` under Drive's `live_deployment/acceptance/`.
This checks runtime behavior, not forgetting. Step 3 starts the password-protected app and tunnel,
then prints the HTTPS URL. Set a password of at least 12 characters.
The review page must show **Review screen v2**. Rerun Step 3 to restart the app
with the same Drive state. The optional stop cell defaults to false, so Run all
does not stop the demo. The old notebook 25 now redirects to this final notebook.

The original artifact directory is:
`MyDrive/verifiable-unlearning/checkpoints/original_lora_balanced_v2`.
The application uses the ten-artist ORIGINAL model. The one-artist modular
pilot remains experimental evidence; its adapter is not substituted for the
ten-artist ORIGINAL model.

Generation supports uploaded images and text prompts, fixed seeds, output
downloads, version selection, and candidate previews. Uploaded bytes and
generated image bytes live only in the session; metadata is persisted. The
research pipeline disables the default safety checker, as in the experiments.

Revocation submits a pending request. Processing constructs or reuses a UCE
delta for the entire revoked set, from immutable ORIGINAL projection weights.
The current construction parameters match `configs/uce_final_v2.yaml`.
The same artist prompt is used for ORIGINAL and candidate inference. The
application never substitutes a refusal or a prompt blocklist for editing.

Build completion does not activate a version. For **verified promotion**, upload a measured
evaluation bound to the displayed candidate ID and delta hash. Required fields:
`candidate_id`, `delta_sha256`, `level` (FULL/PARTIAL), `metrics`, `sample_counts`, and boolean
`flags`: target_removal, retention, content, quality, residual_information.
Both `metrics` and `sample_counts` must contain those five dimension names.
Each metric dimension contains named finite numeric measurements; each count
is an integer of at least two. This minimum is a schema sanity check, not a
claim of sufficient statistical power. Download the candidate-bound template
from the review page and populate it with actual results. The blank template
is deliberately ineligible for promotion.
FULL also requires `reference_sha256`. These are reviewer-supplied evidence,
not metrics generated automatically by the app. All flags must pass before
the reviewer can approve. The earlier failed UCE evidence cannot authorize a
new candidate. Rejection preserves active permissions and the active model.

For a course demonstration with incomplete or failed evaluation, use the
separate **Activate for demo — unverified** action. Enter the reviewer name and
notes, then tick the acknowledgement after inspecting the candidate. This
changes the serving model and simulated permissions, but records the request
as `demo_activated`, sets verification to `UNVERIFIED`, and explicitly records
`successful_unlearning: false`. Existing failed evidence remains attached.
This action is operational approval for the demo, not a verification result.

After an approved promotion, Generate defaults to that active version.
Re-grant submits another request whose candidate is recomputed from ORIGINAL
without the re-granted artist. An empty revoked set produces zero deltas.
Approvals, rejection, and generation are recorded in the persistent audit.

## Runtime acceptance check

The GPU path has **not been run by Codex**. Before presenting the deployment,
run Step 2's benchmark and automated six-generation acceptance check, then generate one text image and one uploaded-image
output, construct one candidate, preview it, reject it, export audit JSON,
restart the app, and confirm persistence. The notebook lists these steps.
Report any traceback; the dependency pins and real artifact loading require
this T4 acceptance run. CPU workflow tests do not validate GPU compatibility.

The current scientific evidence still does not support successful forgetting.
Serving a research preview is permitted; promotion remains blocked without
passing evaluation and human review.

## Operations

Use a single Colab session/process per deployment state directory. Do not open
two notebooks against the same Drive database. A serving session stops after
50 minutes; rerun its start cell with the same state directory to resume.
The notebook's optional final cell stops the app and tunnel only when `STOP_DEMO=True`. Free Colab and temporary
tunnels are demonstration hosting, without persistent availability guarantees.

This is a protected course demonstration, not a production multi-tenant
service: the shared password has no individual user roles, and the deployment
registry stores serialized state in SQLite. Larger deployments need normalized
transactional storage, role-based authentication, a durable GPU service, and
backups. These limits are distinct from whether the UI actions function.

## Repeatable CPU checks

```powershell
py -3.12 -m venv .audit-venv
.\.audit-venv\Scripts\python.exe -m pip install -r requirements-test-cpu.txt
.\.audit-venv\Scripts\python.exe -m pip check
.\.audit-venv\Scripts\python.exe -m pytest -q
.\.audit-venv\Scripts\python.exe scripts/check_app_health.py
```

Tests use isolated databases and fake inference where GPU calls are involved.
The HTTP check starts a separate loopback server and verifies its shutdown.
It does not disturb your running app or write generated images. See
[PROJECT_AUDIT.md](PROJECT_AUDIT.md) for measured coverage and remaining work.
