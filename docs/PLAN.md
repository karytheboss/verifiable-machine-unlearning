# Modular unlearning continuation plan

Application work resumed on 2 November at the user's request: replace mock UI
actions with persistent governance and connect the existing ORIGINAL adapter
to LIVE generation and UCE previews. No retraining is required. Deployment
instructions and the remaining GPU acceptance gate are in
[DEPLOYMENT.md](DEPLOYMENT.md).

> **Scope freeze, 1 November 2026:** The user stopped additional training and
> tuning. This document records the earlier research plan; its remaining GPU
> jobs are deferred and are not completion claims. The final scoped result is
> summarized in [REPORT.md](REPORT.md). Only the Van Gogh modular adapter was
> trained, and no model passed verification or human promotion.

## Research question

Can a creator's revoked style be removed from this text-to-image system with
verifiable evidence and without harming other creators' styles, and what does
that cost relative to approximate editing? This project controls only its own
fine-tuning contribution, not knowledge in the frozen SD1.5 base.

H1: Removing one creator's isolated adapter leaves all retained adapter files
and deterministic retained-style outputs unchanged. H2: UCE and retain-only
fine-tuning may remove some target signal while damaging other styles. H3:
modular revocation is fast at request time but needs ten training runs and
more adapter storage. These are hypotheses; report actual measurements.

## Current evidence

The prior monolithic ORIGINAL and three reference adapters exist on Drive.
UCE v1 had a degenerate target preview. UCE v2 failed retained-style and image
sanity gates. The later context-preservation pilot had visibly damaged Monet
and Dali outputs; its numeric report is unavailable. All remain failed or
unverified candidates. No model was promoted. Preserve their code and records.

## MUST

1. Extend CPU versioning with immutable granted-adapter sets, dataset version
   exclusions, adapter artifact hashes, tombstones, escrow status, and review
   gating. Retain the UCE version path. Test revoke, verify, review, promote,
   re-grant and audit with dummy adapters.
2. Freeze artist-to-token mapping after an SD1.5 tokenizer audit. Build a new
   hash-versioned caption manifest from the 100-image artist_train splits,
   excluding real names and movement/style labels. Keep old manifests intact.
3. Train ten independent rank-8 artist LoRAs at 384 px. A benchmark determines
   steps that fit a 45–60-minute T4 session. Save adapter/checkpoint state to
   Drive and resume safely. Never commit weights or images.
4. Add modular inference. A granted style loads exactly its adapter and token;
   a revoked style request still returns an image from the frozen base without
   the revoked adapter. Record the route and active set. The base's residual
   artist prior remains a separate measured limitation.
5. Verify structural exactness (hashes, active-store absence, lineage, audit)
   and empirical output behavior (target style, retained outputs, content,
   approximate denoising-loss MIA, base prior, cost). Use fixed prompts, seeds,
   content and sample counts. Human review controls promotion.
6. Build LIVE Colab and honest REPLAY presentations, report, figures, and a
   three-minute demo. Every claim links to a small result artifact.

## SHOULD / STRETCH

SHOULD: retain-only continued fine-tuning of the monolithic LoRA for three
focal artists, on the same evaluation plan. STRETCH: style blending, ESD-LoRA,
multi-artist requests. Existing UCE is the approximate baseline; its current
screenshots are qualitative unless original generated files are available.

## GPU jobs and bounds

- Ten independent artist training jobs, assign across free Colab accounts.
  Each starts with a 4-step it/s and VRAM benchmark; cap at 50 minutes per
  session and checkpoint every 100 training iterations (25 optimizer updates
  with accumulation 4). Planned VRAM ceiling 12 GiB.
- Modular paired generation, base-prior probe, and fixed-noise loss collection
  are separate resumable T4 notebooks, each benchmarked and capped at 45–50
  minutes, planned VRAM ceiling 8/8/12 GiB respectively.
- Retain-only jobs are three optional 50-minute sessions.
- Target at most 300 new generation images, hard ceiling 400. Three focal
  artists get paired target txt2img/img2img and three retained styles; the
  other seven get reduced checks. Compare before/after within each method on
  matching prompts, content and seeds. Do not infer a common pretrained model
  history from the old REFERENCE adapters.

## Gates

CPU tests and smoke flow precede training. Token audit precedes all ten jobs.
One artist training and inference pilot must work before parallel training.
Structural checks and paired outputs precede broader generation. A human
reviewer must approve evidence before any candidate becomes ACTIVE. Failed
candidates remain immutable audit evidence.
