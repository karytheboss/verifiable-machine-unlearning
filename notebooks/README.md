# Colab notebooks

- `00_wikiart_label_audit.ipynb` — metadata-only artist label/count audit.
- `01_wikiart_subset_build.ipynb` — resumable curated subset builder. It streams
  source parquet files and stores only the 1,200 selected 384px images and small
  manifests on Drive.
- `02_original_lora_benchmark.ipynb` — short synthetic T4 benchmark.
- `03_train_original_lora.ipynb` — corrected artist-balanced ORIGINAL LoRA run.
  Use its `original_lora_balanced_v2` Drive output; earlier `original_lora`
  outputs omit three artists because of grouped manifest order.
- `04_reference_van_gogh.ipynb`, `05_reference_monet.ipynb`, and
  `06_reference_dali.ipynb` — independent T4 runs that use the ORIGINAL recipe
  and exclude one artist's curated training images each.
- `07_uce_deltas.ipynb` — checks ORIGINAL and the three references, benchmarks
  UCE on the T4, then saves resumable cross-attention deltas for ten singleton
  revoked sets and two multi-artist sets. The deltas are not verification results.
- `08_generation_probe.ipynb` — small paired Van Gogh generation probe at
  512px (ORIGINAL, UCE, REFERENCE; txt2img and img2img). Its synthetic content
  fixture checks the path and creates a visual grid, not a style-removal score.
- `09_img2img_calibration.ipynb` — follows up the weak synthetic-fixture
  img2img response with a public-domain NASA astronaut photo, comparing three
  strengths within the planned UI slider range. Still a diagnostic, not a
  forgetting metric.
- `10_calibration_metrics_cpu.ipynb` — CPU-only exploratory CLIP style-prompt
  margin and DINOv2 content similarity for those three strengths. One image per
  cell is not a statistically valid verification result.
- `11_artist_probe.ipynb` — pinned CLIP/DINOv2 embedding extraction for all
  1,200 real subset images, followed by CPU linear probes on the 100/20
  train/held-out artist splits and a preregistered separability gate.
- `12_evaluation_scenario.ipynb` — parameterized, independent T4 run for one
  revoked artist. Its first 52-image Van Gogh run is a rejected v1 pilot; do
  not use it for the final corpus.
- `13_uce_strength_sweep.ipynb` — tuning-only Van Gogh comparison of four
  weaker/preservation-heavy UCE settings after the first formal pilot failed
  visual sanity. Its 24 images are excluded from the final evaluation corpus.
- `14_uce_sweep_metrics_cpu.ipynb` — CPU-only, hash-validated artist-probe,
  CLIP, DINO, and gross-collapse diagnostics for those four tuning candidates.
- `15_build_uce_v2_deltas.ipynb` — rebuilds all 12 UCE artifacts from ORIGINAL
  with the sole tuning-qualified weak setting, into a new versioned Drive
  directory. The artifacts remain candidates pending multi-prompt validation.
- `16_evaluation_scenario_v2.ipynb` — clean v2 formal generation with new
  prompts/seeds and UCE v2 artifacts: 38 FULL or 28 PARTIAL outputs per artist,
  stored separately from the rejected pilot.
- `17_validate_van_gogh_v2_cpu.ipynb` — CPU hash and metric gate for the first
  38-image v2 scenario before the other nine artists may run in parallel.
- `18_uce_context_pilot.ipynb` — bounded follow-up to the failed v2 retention
  gate. Benchmarks and builds one Van Gogh delta with contextual preservation,
  generates 12 diagnostic images, and reports target/retention/content proxies.
  Its outputs are tuning evidence, never formal verification or promotion.
- `19_train_modular_artist.ipynb` — parameterized single-artist T4 training
  with pseudonymous captions, a four-step benchmark, Drive checkpoints, and
  fresh-runtime resume. Start with Van Gogh before parallel artist training.
- `20_modular_style_pilot.ipynb` — eight paired BASE/ADAPTER images on a T4,
  using the completed Van Gogh adapter, pseudonymous prompts and fixed seeds.
  Its grid tests style learning and content usability before parallel runs.
- `21_modular_style_pilot_metrics_cpu.ipynb` — CPU hash checks and exploratory
  CLIP probe/style and DINO content diagnostics for the eight Van Gogh pilot
  images. Results still need visual review before expanding training.
- `22_extend_modular_van_gogh.ipynb` — controlled T4 continuation from the
  finished 700-iteration checkpoint to 2400 iterations, with a new Drive
  directory and recipe/schedule validation. The original adapter stays intact.
- `23_extended_modular_style_pilot.ipynb` — repeats notebook 20's exact
  eight-image prompts, content, and seeds with the 2400-iteration adapter,
  saving the paired BASE/ADAPTER results in a new Drive directory.
- `24_compare_modular_style_pilots_cpu.ipynb` — CPU hash validation and paired
  CLIP/DINO diagnostics for the 700- and 2400-iteration Van Gogh pilot runs.

Do not commit downloaded images, source parquet files, zip archives, or model
weights to this repository.
