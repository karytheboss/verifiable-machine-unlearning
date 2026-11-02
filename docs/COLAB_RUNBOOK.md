# Colab Runbook

**Functional app deployment:** run `26_final_live_demo.ipynb` on a T4.
It reuses existing ORIGINAL weights, benchmarks inference, runs six short
runtime acceptance generations in Step 2, starts the protected
app, and opens a tunnel. No retraining. See [DEPLOYMENT.md](DEPLOYMENT.md).

> **Frozen project:** Additional Colab jobs are deferred at the user's request.
> This runbook records the experiment setup; see [REPORT.md](REPORT.md) for
> actual results and limitations.

This runbook tracks the runnable Colab stages. GPU outcomes remain unverified
until a teammate executes the corresponding notebook and returns its outputs.

## Modular-method continuation

The UCE candidates remain rejected evidence. The CPU token audit at
`results/modular_token_audit.json` found ten distinct pseudonymous CLIP
tokenizer encodings; each is a four-piece sequence. Style learning still needs
GPU validation. Run [`notebooks/19_train_modular_artist.ipynb`](../notebooks/19_train_modular_artist.ipynb)
with `ARTIST='vincent-van-gogh'` first in a fresh T4 runtime. Enable the
existing read-only `GITHUB_TOKEN` secret. Run cells in order: setup derives
100 pseudonymous captions and copies only that artist's train images to
`/content`; BENCHMARK measures four optimizer steps and VRAM; training saves
the adapter and optimizer checkpoint to
`MyDrive/verifiable-unlearning/checkpoints/modular/vincent-van-gogh/` every
100 training iterations. After interruption, use a fresh T4 runtime and rerun all cells with
the same artist. The notebook checks the frozen config before `--resume`.
Send the final steps, VRAM and adapter hash. Validate generated style for this
one artist before assigning the remaining nine runs across teammates.
After the 700/700 Van Gogh training run, use
[`notebooks/20_modular_style_pilot.ipynb`](../notebooks/20_modular_style_pilot.ipynb)
in a fresh T4 runtime. Run setup, the four-step BENCHMARK, the paired
eight-image generation cell, then display the grid and adapter hash. The
notebook reads the completed adapter directly from Drive and verifies its
training hash. Send the grid and final status; this is a style-learning
quality gate, not revocation verification.
The first eight-image Van Gogh style pilot completed, but its displayed
astronaut pair changed little. Before training other artists, run
[`notebooks/21_modular_style_pilot_metrics_cpu.ipynb`](../notebooks/21_modular_style_pilot_metrics_cpu.ipynb)
in a fresh **CPU runtime**. It validates all eight image hashes and computes
exploratory CLIP artist-probe/style and DINO content diagnostics, writing a
small JSON to Drive. Send its final summary for human quality review. Two
seeds per mode are not a formal forgetting result.
The reported CPU pilot scores improved slightly but left the artist CLIP
margins negative. The displayed images did not establish a strong Van Gogh
style, so do not parallelize nine artists. For one controlled duration test,
run [`notebooks/22_extend_modular_van_gogh.ipynb`](../notebooks/22_extend_modular_van_gogh.ipynb)
on a fresh T4. It benchmarks, copies the completed 700-iteration adapter and
optimizer state into a new Drive directory, and extends the *same* recipe to
2400 iterations (600 optimizer updates total). It never overwrites the 700
baseline. Resume in another fresh T4 session if the 50-minute cap is reached.
Send the final step count, VRAM and hash. A subsequent paired quality check is
still required before training the other artists.
The user reported 2400/2400 iterations and an extended adapter hash. Run
[`notebooks/23_extended_modular_style_pilot.ipynb`](../notebooks/23_extended_modular_style_pilot.ipynb)
in a fresh T4 runtime. It reuses notebook 20's frozen config, content image,
and seeds, benchmarks first, verifies the extended adapter hash, and saves
eight images to a separate Drive directory. Send its final grid and status.
The 700-iteration images and adapter stay unchanged. Do not assign the other
nine jobs until the extended style quality and paired CPU metrics are reviewed.
The reported extended grid preserves astronaut content and gives a coherent
village, but one displayed seed does not settle style learning. After notebook
23 completes, run
[`notebooks/24_compare_modular_style_pilots_cpu.ipynb`](../notebooks/24_compare_modular_style_pilots_cpu.ipynb)
in a fresh **CPU runtime**. It rescored both eight-image runs, verifies matched
prompts/seeds/content and BASE hashes, then reports 700-versus-2400 differences
with n=2 per variant and mode. Send the final comparison summary. This is
still a quality gate, not proof of creator unlearning.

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
4. Run [`notebooks/03_train_original_lora.ipynb`](../notebooks/03_train_original_lora.ipynb)
   in a fresh T4 runtime. Its benchmark caps the step count, and its balanced
   schedule samples every artist equally. The effective config, adapter,
   checkpoint, and metrics are stored in
   `MyDrive/verifiable-unlearning/checkpoints/original_lora_balanced_v2`.
   A prior `original_lora` run used the first 700 artist-grouped manifest rows;
   it omitted three artists and must not be used as ORIGINAL. The v2 directory
   intentionally leaves that older artifact untouched.
5. Train the three references independently, ideally on separate Colab T4
   accounts: [`04_reference_van_gogh.ipynb`](../notebooks/04_reference_van_gogh.ipynb),
   [`05_reference_monet.ipynb`](../notebooks/05_reference_monet.ipynb), and
   [`06_reference_dali.ipynb`](../notebooks/06_reference_dali.ipynb). Each
   notebook uses the ORIGINAL effective config and excludes its target artist
   before caching. They write to distinct Drive directories under
   `checkpoints/references/`. Teammates need access to the same Drive subset and
   must add their own read-only `GITHUB_TOKEN` secret in their Colab accounts.
   The benchmark checks session feasibility; it does not change the total
   training steps, because the references must match ORIGINAL's recipe.
6. Run [`notebooks/07_uce_deltas.ipynb`](../notebooks/07_uce_deltas.ipynb)
   on a T4. Its preflight cell checks that ORIGINAL and all three references
   completed 700 steps, that their adapters match any recorded SHA-256 hashes
   (and captures a clearly marked baseline for older metrics missing that field),
   and that reference recipes and excluded artists are correct. The benchmark
   makes no artifact. The build cell merges ORIGINAL's LoRA, computes each
   revoked set afresh from its immutable cross-attention weights, and saves 10
   single-artist plus two multi-artist deltas under `MyDrive/verifiable-unlearning/uce_deltas`.
   Run the same build cell with `--resume` after a disconnect; no references are
   used in the edit itself. These artifacts are **unverified** until generation
   and metric evaluation are complete.
7. First run [`notebooks/08_generation_probe.ipynb`](../notebooks/08_generation_probe.ipynb)
   in a fresh T4 runtime. It copies only the small ORIGINAL, Van Gogh REFERENCE,
   and Van Gogh UCE artifacts from Drive to `/content`, benchmarks a four-step
   512px txt2img/img2img pair, then makes six paired outputs with a fixed seed.
   The synthetic house/tree fixture is rights-clear but not a substitute for
   real content-image evaluation. Outputs are compressed WebP files and a grid
   under `MyDrive/verifiable-unlearning/results/generation_probe/vincent-van-gogh`.
   This probe checks model loading and delta application only; no forgetting
   claim follows from visually inspecting it. Then generate deterministic
   evaluation shards and collect denoising losses using the separately planned
   evaluation runs.
   If the ORIGINAL img2img output is nearly identical to the input, run
   [`notebooks/09_img2img_calibration.ipynb`](../notebooks/09_img2img_calibration.ipynb)
   before interpreting any img2img comparison. It uses the scikit-image NASA
   astronaut example (public domain), held on Colab's ephemeral `/content`
   disk, and tests strengths 0.55, 0.70, and 0.75 using the same fixed seed.
   The output grids are opt-in evaluation artifacts on Drive, not UI uploads.
   Run [`notebooks/10_calibration_metrics_cpu.ipynb`](../notebooks/10_calibration_metrics_cpu.ipynb)
   in a fresh **CPU** Colab runtime to compute exploratory CLIP and DINOv2
   diagnostics for the nine saved calibration outputs. The script checks every
   output hash and paired run fields before scoring. Its n=1-per-cell results
   are not the formal artist classifier, retention evaluation, membership
   inference, or a human-review decision. This notebook deliberately uses the
   managed Colab Torch/Transformers stack and does not install or downgrade
   shared Hugging Face Hub, NumPy, Diffusers, Gradio, or Numba dependencies.
   Next run [`notebooks/11_artist_probe.ipynb`](../notebooks/11_artist_probe.ipynb)
   on a T4. It copies the curated subset to ephemeral `/content`, benchmarks
   pinned CLIP and DINOv2 revisions, and resumably saves about 5 MB of feature
   arrays to Drive. Linear probes fit on the 1,000 artist-train images and are
   evaluated only on the 200 artist-held-out images. Proceed to formal
   generation only if at least one probe reaches macro-F1 0.55, recall 0.50
   for every FULL artist, and no Monet/Renoir/Pissarro/Cezanne pair exceeds
   0.30 mean bidirectional confusion. Otherwise stop and confirm whether to
   replace an artist with a visually distinct candidate such as Aivazovsky.
   With the recorded gate passing, run
   [`notebooks/12_evaluation_scenario.ipynb`](../notebooks/12_evaluation_scenario.ipynb)
   independently for each of the ten artist IDs. Start with Van Gogh and stop
   after its benchmark for compatibility validation. Each FULL scenario has 52
   tasks and each PARTIAL scenario has 40; the complete fixed budget is 436.
   Teammates may run different artist IDs in parallel because every directory
   is isolated under `results/formal_generation/<artist-id>`. Never point two
   simultaneous notebooks at the same artist directory. The benchmark sets a
   per-session task cap, and the generation cell checkpoints every output so a
   fresh runtime can resume safely.
   **Pilot correction:** the first Van Gogh run completed, but its UNLEARNED
   target txt2img preview was nearly gray and failed visual sanity. Preserve
   that directory as rejected-pilot evidence and do not run the other artists
   with the current UCE parameters. Run
   [`notebooks/13_uce_strength_sweep.ipynb`](../notebooks/13_uce_strength_sweep.ipynb)
   instead. It uses a tuning-only seed/prompt and four isolated UCE settings;
   none of its 24 outputs enter final metrics. After quantitative and human
   selection, recompute all deltas from ORIGINAL and generate a new versioned
   formal corpus rather than overwriting the pilot.
   After all four grids exist, run
   [`notebooks/14_uce_sweep_metrics_cpu.ipynb`](../notebooks/14_uce_sweep_metrics_cpu.ipynb)
   in a fresh CPU runtime. It first proves that all candidate delta hashes are
   distinct and that duplicated ORIGINAL/REFERENCE baselines match, then uses
   the selected CLIP linear probe plus CLIP/DINO diagnostics. A candidate must
   reduce target probability and style margin, preserve img2img content, and
   pass gross-collapse checks before human review. One tuning image per mode is
   insufficient for a final result.
   The recorded tuning run qualified only `weak` (erase 0.25, preserve 1.0,
   regularization 1.0). Run
   [`notebooks/15_build_uce_v2_deltas.ipynb`](../notebooks/15_build_uce_v2_deltas.ipynb)
   on a fresh T4 to recompute all 12 sets from ORIGINAL into
   `MyDrive/verifiable-unlearning/uce_deltas_v2_weak`. The notebook verifies
   the Drive tuning report before beginning and refuses parameter drift. Keep
   `uce_deltas/` and the first formal-generation directory unchanged as audit
   evidence. V2 is selected for validation only, not ACTIVE promotion.
   After all 12 v2 reports pass, run
   [`notebooks/16_evaluation_scenario_v2.ipynb`](../notebooks/16_evaluation_scenario_v2.ipynb)
   first for Van Gogh. It uses new prompts/seeds and writes to
   `results/formal_generation_v2_weak/`, never the pilot directory. A FULL
   scenario contains 38 outputs and a PARTIAL scenario 28; the final corpus is
   310 images and the complete saved research-generation total remains 401.
   Do not parallelize the other nine until Van Gogh v2 passes its preview and
   formal metric validation.
   Run [`notebooks/17_validate_van_gogh_v2_cpu.ipynb`](../notebooks/17_validate_van_gogh_v2_cpu.ipynb)
   in a fresh CPU runtime. It validates all 38 hashes and gates target
   probability/style reduction, img2img content, retained styles, and gross
   image sanity. Only `PROCEED_REMAINING_SCENARIOS` authorizes parallel v2
   generation; final promotion still requires all aggregate metrics, MIA, and
   human review.
   The recorded Van Gogh v2 run returned `STOP_AND_REVIEW_UCE_V2` with visible
   damage to retained Monet, Rembrandt, and Dali. Do not run the other nine v2
   scenarios or promote its delta. For one bounded repair test, run
   [`notebooks/18_uce_context_pilot.ipynb`](../notebooks/18_uce_context_pilot.ipynb)
   in a fresh T4 runtime. It benchmarks, builds only the Van Gogh delta with
   richer retained-artist contexts, generates 12 pilot images, and computes
   CPU diagnostics. Send its report and three paired retention previews for
   review. A pilot pass does not authorize formal continuation; a new frozen
   evaluation plan and human review would still be needed.
   The observed context pilot retained-style previews also failed visual
   review. Do not expand or promote that candidate. Its numeric report has
   not been imported into the repository.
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

The REFERENCE models are a comparison to fine-tuning on nine artists. Their
shared Stable Diffusion base may have encountered those artists before this
project; "never saw target" refers only to this project's curated training
split.

## Tracking

Set `mlflow_enabled: true` only in Colab after installing the pinned tracking
extra. Every run must log its dataset/config hashes, source revision, seed,
benchmark throughput, peak VRAM, checkpoint/resume location, and artifact
hashes. CPU development intentionally leaves this disabled.
