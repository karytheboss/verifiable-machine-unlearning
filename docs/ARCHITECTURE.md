# Architecture

The system separates CPU-testable governance logic from GPU model operations.
Requests, consent history, lineage, model/version registries, audit evidence,
metric aggregation, reports, and REPLAY UI run locally. Stable Diffusion
training, UCE editing, image generation, and denoising-loss collection run in
bounded Colab jobs.

## Model-version invariant

The legacy UCE baseline defines a candidate from immutable monolithic ORIGINAL
and a revoked-artist set, never a chain of edits. Its failed evidence remains.
The modular method defines a version by frozen SD1.5 base, derived dataset
manifest hash and the sorted granted artist-to-adapter hashes. A revocation
removes the artist's adapter from the active set and creates dataset version
n+1 excluding that artist's training data. Remaining adapters are byte-identical.
An escrow copy exists only for simulated re-grant and is never a serving route.
Neither method can remove artist knowledge already in SD1.5 pretraining.

## Promotion transaction

A submitted request is validated and analyzed before an unlearning operation
can create a candidate. Verification then assigns FULL or PARTIAL evidence.
Only a recorded human approval permits promotion. Promotion supersedes the
previous active model and makes the consent state effective in one transaction.
The same transaction appends the effective-consent and promoted-model events to
the persisted hash chain. A rejected or mismatched review rolls back all of
those changes.

## Experiment tracking

MLflow remains optional during CPU development. The code uses a no-op tracker
when tracking is disabled and raises a clear error when MLflow is explicitly
enabled without its optional dependency. Colab runs will enable the pinned
tracking extra and log configuration hashes, benchmark results, artifacts, and
measured metrics to the local file store on Drive.

## Upload privacy

The LIVE inference path will decode uploaded images in memory. Generation logs
may record a content hash, parameters, seed, model version, and revoked set, but
will not store the uploaded bytes unless a user explicitly opts in.
