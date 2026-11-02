# Application audit — 2 November 2026

The CPU application has been exercised and repaired. Actual T4 runtime
acceptance and successful scientific unlearning are separate unfinished checks.
Neither passing software tests nor demo activation establishes forgetting.

## What was run

- A new Python 3.12 virtual environment installed `requirements-test-cpu.txt`.
- The complete automated suite passed: 98 tests, including all six Streamlit
  pages, authentication, request/review/promotion/re-grant, persistence, audit,
  invalid inputs, concurrent requests, metrics, and notebook syntax.
- CPU tensors and fake inference exercised restoration of ORIGINAL, prevented
  cumulative patches, preserved artist prompts and checked active-model selection.
  These tests did not load Stable Diffusion or produce research images.
- A real local Streamlit server returned HTTP 200 for its root and health
  endpoint, then stopped with its port released. The initial test harness hit
  a Windows temporary-log cleanup race; the repeatable health script avoids
  deleting an open log and verifies shutdown explicitly.
- Dependency validation reported no broken requirements in the clean CPU
  environment. This does not validate Colab's CUDA package environment.
- The direct CPU smoke script completed the revoke, candidate, verification
  stub, human review, promotion, audit and re-grant flow without relying on a
  manually configured `PYTHONPATH`.

Small machine-readable evidence is in `results/qa_cpu_summary.json` and
`results/qa_http_health.json`. Reproduction commands are in DEPLOYMENT.md.

## Repairs made

- Generate follows a newly activated version and warns when an older displayed
  image was served by a different version.
- Candidate identity no longer depends on filesystem paths or construction
  timing. Identical artifacts can be relocated without creating a new model.
- Delta keys, shapes and finite values are checked before modifying any model
  parameter. Every generation restores ORIGINAL before applying its selected edit.
- Runtime model components resolve to one immutable base snapshot. The registry
  detects a changed base revision; this cannot prove the historical training
  revision if that older run did not record it.
- Corrupt audit chains and invalid active-model state stop writes. Concurrent
  requests cannot independently create two pending operations.
- Review evidence requires candidate/delta identity, numeric measurements and
  sample counts. Empty metrics and boolean or non-finite measurements are rejected.
  Uploaded measurements remain reviewer-supplied, not independently recomputed.
- Unicode passwords, invalid JSON, heterogeneous audit payloads and small-sample
  metric edge cases no longer fail through the previously identified paths.
- Startup checks existing artifacts and their benchmark identity. The final
  notebook adds a resumable T4 acceptance check before opening the app.

## What is still bad or incomplete

The supplied UCE v2 evidence failed retained-style and image-sanity gates.
The modular experiment trained one artist and returned mixed pilot metrics.
There is no valid basis for claiming all ten artists are successfully forgotten
on request. The app can serve real edited weights for a course demonstration,
but those activations remain UNVERIFIED and successful_unlearning is false.

The complete cross-artist evaluation, residual-information collection and
aggregate quality/retention evidence have not been completed. Existing metric
utilities and manual evidence upload do not substitute for that experiment.
References exclude target data only from this project's fine-tuning; the shared
base may already encode the artist. FULL means a reference comparison exists,
not proof of complete erasure.

This deployment supports a single protected course-demo session. A shared
password, serialized SQLite deployment state on Drive and a temporary Colab
tunnel are not a production multi-user service. Durable GPU hosting, individual
roles, normalized deployment storage and tested backups remain production work.
Audit hashing detects accidental changes; an administrator able to rewrite
the database can rewrite and rehash the chain. It is not externally notarized.

## Exact remaining execution boundary

Run `notebooks/26_final_live_demo.ipynb` on the user's T4: Step 1 setup, Step 2
BENCHMARK and runtime acceptance, Step 3 launch. No retraining is required.
Step 2 uses six four-step generations and saves JSON after each stage. It tests
both generation modes, candidate caching and restoration after edits/re-grants;
it saves no images and makes no style-quality claim. A failure must be fixed
before treating the live runtime as accepted. GPU code was not run locally.

After launch, use the real interface to submit a request, build and preview its
candidate, activate it explicitly for the demo, generate again, export the
audit and restart the app to check the persisted state. Verified promotion still
requires valid measured evidence and a human reviewer.
