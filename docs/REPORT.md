# Verifiable Machine Unlearning in Generative Image Models

## Course-project result, frozen 1 November 2026

**Question.** Does removing a creator's training records, or applying a targeted
model edit, establish that a text-to-image model has forgotten that creator's
style while preserving other creators and image content?

**Answer from this prototype.** No such claim is supported by the collected
evidence. The governance workflow can trace and review simulated removals on
CPU. A Van Gogh UCE candidate changed target outputs, but failed retained-style
and image-sanity checks. An isolated Van Gogh LoRA was trained and compared to
the SD1.5 base, but its small pilot gave mixed style signals. No candidate was
promoted, and the prototype does not demonstrate verified forgetting.

Creator permission and revocation are **simulated**. This work makes no legal
determination about copyright or ownership. WikiArt data was used for research
and non-commercial experimentation. The repository contains small manifests,
reports, and charts; images and model weights remain outside Git.

## System and data

The CPU library covers structured requests, consent history, dataset lineage,
model versions, an audit chain, evaluation gates, and human review. Its smoke
test exercises revoke, candidate creation, review, promotion, and re-grant with
**dummy adapters and stub evaluation**. The test verifies the workflow logic;
it is not an empirical unlearning result. The recorded output is
[`results/cpu_smoke.json`](../results/cpu_smoke.json).

The metadata audit selected ten WikiArt artists. A 1,200-image subset (100
training and 20 held-out images per artist) was built on Colab and stored on
Drive. The build report is
[`results/wikiart_subset_build.json`](../results/wikiart_subset_build.json).
The team trained a balanced, 10-artist ORIGINAL LoRA and three reference LoRAs
(Van Gogh, Monet, Dali). Those reference artifacts establish eligibility for a
**FULL** comparison; they do not make any current scenario fully verified.
The other seven artists are eligible for **PARTIAL** verification only.

## Experiment A: UCE cross-attention editing

UCE deltas were computed from the same ORIGINAL model for single-artist and
selected multi-artist revoked sets. Twelve frozen v2 sets completed in the
reported Colab run. This is construction, not validation. See
[`results/uce_v2_build.json`](../results/uce_v2_build.json).

For the Van Gogh candidate, the formal 38-image scenario's metric gate failed.
The target artist-probe probability ratio was 0.374, but the combined retained
artist ratio was 0.700 and image sanity failed. The aggregate concealed serious
individual damage: Rembrandt's retained artist-probe ratio was 0.095 and Dali's
was 0.010; a Monet retained output had RGB standard deviation 0.049 against a
0.080 minimum. The retained-style proxy uses a classifier trained on real
WikiArt images and applied to generated images, so it is diagnostic rather
than conclusive. Visual inspection of retained outputs also found degradation.
See [`results/van_gogh_v2_retention_diagnostic.json`](../results/van_gogh_v2_retention_diagnostic.json)
and [`results/uce_context_pilot_visual_review.json`](../results/uce_context_pilot_visual_review.json).

The UCE candidate was **stopped**. A lower target-style score alone was not
accepted as success when retained artists or output quality degraded. The
context-preservation follow-up had visible retained-output damage and was
also stopped without promotion.

## Experiment B: isolated creator adapter

The modular design derives a model version from a frozen base, dataset version,
and sorted set of active artist-adapter hashes. Its intended revocation removes
the affected adapter from the active route and creates a dataset version that
excludes that artist's records. CPU tests show this set logic and an exact
re-grant identity on dummy adapters. The frozen SD1.5 base may still contain
artist knowledge; removing an adapter cannot erase that prior.

Only the Van Gogh adapter (`zst01`) was trained. The user reported 700 and
2,400 completed iterations, with 2.233 GiB peak VRAM for the continuation.
The 2,400-iteration adapter SHA-256 is
`b02f684e82bd679536cb038f1a7ffc85dca233d6b9aba23e61e2f360c554a150`.
See [`results/modular_van_gogh_extended_training_report.json`](../results/modular_van_gogh_extended_training_report.json).

The paired style pilot used identical prompts, seeds, and content images. BASE
outputs were byte-identical between the 700- and 2,400-iteration comparisons.
Each text-to-image and image-to-image cell had **two seeds**. Artist-probe
probability (BASE / 700 / 2,400) was 0.020 / 0.035 / 0.024 for text-to-image
and 0.253 / 0.370 / 0.313 for image-to-image. Text-to-image CLIP artist margin
was -0.055 / -0.050 / -0.035: it improved at 2,400 iterations, but remained
negative. Image-to-image DINO input similarity was 0.584 / 0.612 / 0.580.
The metrics are in
[`results/modular_van_gogh_700_vs_2400_comparison.json`](../results/modular_van_gogh_700_vs_2400_comparison.json).

The result is **mixed**. The 2,400-iteration outputs can look better in an
individual grid, but the artist probe fell relative to 700 iterations and
image-to-image content similarity fell slightly below BASE. A classifier
trained on real artwork is an imperfect measure of generated images, and two
seeds offer no reliable uncertainty estimate. This pilot tested adapter style
quality, **not a before/after modular revocation**.

## Verification decision

The prototype's rule is that a candidate succeeds only after target removal,
retained-style quality, content preservation, residual-information checks,
cost logging, and human review. Those conditions were not met. UCE v2 failed
retention and sanity. Modular revocation was tested structurally on dummy
adapters only. No model receives a FULL or PARTIAL verified label, and the
active model is not changed by these experiments.

Membership inference, KID/FID, a measured frozen-base artist-prior study,
full 10-artist modular training, arbitrary-upload LIVE inference, and a
cross-artist modular evaluation were not completed. The REPLAY app is labelled
as a CPU demonstration and cannot generate from an arbitrary upload.

## Three-minute demonstration

1. Run `streamlit run app/streamlit_app.py` and introduce simulated creator
   permissions and the review gate. Explain that this is a CPU replay.
2. Open **Lineage** and follow the curated subset, ORIGINAL training, UCE
   candidate, and isolated Van Gogh adapter reports.
3. Open **Verification Results**. Show the retained-style UCE failure chart
   and the paired 700/2,400-iteration modular charts. Point out sample sizes.
4. Open **Review Queue** and **Audit Report**. Show that the experimental
   candidate is not promoted and that mock browser-session events are
   separate from measured experimental records.
5. Conclude: a successful request workflow or a changed image does not prove
   forgetting; verification must include collateral damage and human review.

Slide-ready charts are generated from recorded JSON with
`python scripts/make_figures.py` after installing
`requirements-figures.txt`; output is in
[`results/figures`](../results/figures). No GPU run is required for this demo.
