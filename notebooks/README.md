# Colab notebooks

GPU notebooks will be added with their corresponding CLI scripts. Each notebook
will clone the repository, install pinned dependencies, mount Drive, benchmark
the T4, invoke a script with resumable arguments, and copy small artifacts back
to Drive and `results/`.

The label audit and subset-builder come first. No notebook may download the full
WikiArt dataset to the local laptop.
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

Do not commit downloaded images, source parquet files, zip archives, or model
weights to this repository.
