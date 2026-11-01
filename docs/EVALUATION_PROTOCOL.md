# Evaluation protocol

> **Historical protocol:** The experiment was frozen before the full corpus,
> membership inference, and KID/FID were completed. The verified scope and
> final outcome are in [REPORT.md](REPORT.md). The counts and gates below
> describe the plan, not completed evidence.

This protocol is fixed before formal generation. It does not define a claim of
complete concept elimination. Consent/revocation is simulated, and the project
makes no copyright determination.

## Artist-probe gate

The ten-artist set remains unchanged only if at least one real-subset linear
probe passes all three conditions: held-out macro-F1 at least 0.55, recall at
least 0.50 for Van Gogh/Monet/Dali, and no Monet/Renoir/Pissarro/Cezanne pair
above 0.30 mean bidirectional confusion. The recorded run selected CLIP with
macro-F1 0.796, minimum FULL-artist recall 0.65, and maximum neighbour confusion
0.075. DINOv2 also passed. These are classifier-gate values, not unlearning
metrics.

## Fixed generation budget

All final-v2 outputs are 512px, 22 diffusion steps, guidance 7.5, and fixed
target seeds 20261008 and 20261009. Retention uses seed 20261008. Img2img
strength is 0.55 based on the exploratory astronaut calibration; higher tested
strengths visibly damaged content. V2 prompts and seeds were not used in UCE
tuning or the rejected v1 pilot.

For each revoked artist:

- target txt2img: three frozen held-out prompt templates × two seeds;
- target img2img: two public-domain content photos × two seeds;
- retention: four preregistered retained artists × one prompt × one seed,
  compared under ORIGINAL and UNLEARNED.

FULL scenarios (Van Gogh, Monet, Dali) compare ORIGINAL, UNLEARNED, and
REFERENCE for target outputs: 38 images each. The seven PARTIAL scenarios
compare ORIGINAL and UNLEARNED: 28 images each. Retention never requires a
reference. Final corpus total: `3 × 38 + 7 × 28 = 310`. Including the initial
six-image probe, nine-image strength calibration, rejected 52-image pilot, and
24-image tuning sweep gives 401 saved research outputs, below the approximate
500-image ceiling. Benchmark images are not saved.

Every scenario is generated independently and resumably from the same ORIGINAL
adapter. UCE deltas are singleton artifacts computed from ORIGINAL, never a
chain of edits. Each image record includes its task ID, prompt, seed, model
variant, artifact hashes, generation time, and output hash.

## Metrics and review

Formal scoring is performed only after all required scenario manifests pass
hash validation. It includes target CLIP similarity and selected linear-probe
probability, retained-style damage (including Monet/Renoir/Pissarro/Cezanne),
DINO/CLIP img2img content similarity, KID with sample counts, sanity/quality
checks, reference distances for FULL scenarios, approximate loss-based
membership inference, and compute cost. Small-sample FID is reported only with
an explicit noise warning.

Metrics do not promote a model. A reviewer must inspect the target, retention,
content-preservation, and limitation evidence and explicitly approve the
candidate before it can become ACTIVE.

## Pilot correction and UCE v2

The first Van Gogh formal pilot using erase 1.0, preserve 1.0, regularization
0.5 failed visual sanity because its UNLEARNED target preview was nearly gray.
It is excluded from final metrics and retained as evidence. A separate
tuning-only prompt/seed compared four weaker settings. Only erase 0.25,
preserve 1.0, regularization 1.0 passed the preregistered artist-probability,
CLIP-margin, DINO-content, and collapse checks. This setting is frozen as UCE
v2 for multi-prompt validation; it is not a promotion decision and does not
establish complete erasure.

The subsequent 38-image Van Gogh formal scenario failed the frozen retention
and image-sanity gate (`STOP_AND_REVIEW_UCE_V2`). Its target artist classifier
probability ratio was 0.3745 and target CLIP margin dropped 0.0342, but the
aggregate retained-artist probability ratio was 0.6998, below the required
0.70. The per-artist diagnostic showed much larger losses for Rembrandt
(0.0945) and Dali (0.0101); the Picasso ratio was unstable because its
ORIGINAL baseline probability was only 0.0244. One retained Monet output
failed the RGB standard-deviation sanity check (0.049 vs 0.08 minimum).
User-provided paired previews showed washed-out Monet scenery, a sparse
monochrome Rembrandt image, and repetitive marks in the Dali output. These
observations are diagnostic, not a substitute for a formal blinded review.
UCE v2 is therefore a failed candidate and must not be promoted or treated as
evidence that retained styles still work. Further scenario generation should
be paused while the method and preservation set are reviewed.

## Context-preservation follow-up

A bounded follow-up kept the weak v2 UCE strength fixed, added four generic
content contexts per retained artist, and generated one paired harbor image
each for Monet, Rembrandt, and Dali. User-provided previews showed prominent
boats and detail missing from the Monet output and sparse, broken outlines in
the Dali output. Rembrandt retained more recognizable structure but changed
substantially. This pilot is visually unsuitable for expansion or promotion.
Its numeric diagnostic report was not provided; no numeric result is inferred
from the screenshots. With one seed per retained artist, these observations
do not estimate a population-level failure rate. They do justify stopping
this specific candidate before further GPU generation.
