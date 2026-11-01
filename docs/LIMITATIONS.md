# Limitations

Application update (2 November 2026): the persistent workflow and LIVE inference
backend are now implemented. The T4 acceptance run is pending; see
[DEPLOYMENT.md](DEPLOYMENT.md). The experimental limitations below remain.

The experimental scope was frozen on 1 November 2026. Only Van Gogh has an
isolated modular adapter, and only its paired style pilot was measured. Its
two-seed scores are mixed and do not validate a modular removal. The other
nine modular adapters, base-prior test, loss-based membership inference,
KID/FID, and LIVE arbitrary-upload inference were not completed. No candidate
was promoted. See [REPORT.md](REPORT.md).

- This is a small university research prototype, not a production compliance system.
- Creator consent and revocation are simulated for demonstrating the mechanism.
- The project makes no legal determination about copyright, ownership, or valid claims.
- Modular removal is exact only for this project's isolated LoRA contribution.
  The frozen SD1.5 base may still generate famous-artist traits; dropping an
  adapter cannot remove that pretraining knowledge.
- Demo re-grant uses a labelled escrow adapter copy. Real deletion would need
  to purge it and cached derivatives, then retrain after renewed permission.
- UCE and the selected metrics cannot prove complete elimination of a concept.
- ORIGINAL is Stable Diffusion 1.5 plus a small LoRA, not a foundation model trained here.
- Only three artists have reference adapters that could support FULL verification;
  no completed scenario received a FULL verified outcome.
- The other seven artists could receive PARTIAL verification, but no completed
  scenario received a PARTIAL verified outcome.
- KID/FID and loss-based membership inference were planned but not completed;
  the report makes no claim from them.
- Closely related styles may cause collateral damage or classifier confusion.
- The frozen weak UCE v2 candidate also showed severe collateral damage on
  retained Monet, Rembrandt, and Dali previews in the Van Gogh formal scenario.
  Its formal retention and image-sanity gate failed. No UCE v2 version is
  verified or eligible for promotion on this evidence.
- Adding contextual preservation phrases in a later one-seed pilot did not
  prevent visibly degraded retained Monet and Dali outputs. This candidate
  was stopped without a formal metric claim or promotion.
- A visually different UCE output may also have damaged content. In the initial
  Van Gogh astronaut calibration, strengths 0.70 and 0.75 visibly lost the
  subject's face under UCE; 0.55 is only a provisional candidate pending
  quantitative content and style checks. Single-image grids are diagnostic,
  not evidence of reliable forgetting or content retention.
- The first 52-image Van Gogh formal-generation attempt is retained as a
  rejected pilot: its current-default UCE txt2img preview was nearly gray and
  failed the product's meaningful-output sanity requirement. Those images are
  excluded from final metrics. UCE strength/preservation settings must be
  frozen from a separate tuning-only prompt and seed before new formal runs.
- Free Colab T4 sessions can disconnect, change environments, or exhaust quota.
- REPLAY mode uses precomputed results and cannot generate from arbitrary uploads.
- The WikiArt subset may contain nudity. Research runs disable the default safety
  checker to avoid silent black images; access and presentation still require care.
