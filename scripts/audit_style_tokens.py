"""CPU-only audit of pseudonymous strings with the frozen SD1.5 tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/modular_artists.yaml"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    from transformers import CLIPTokenizer

    config = yaml.safe_load(a.config.read_text())
    tokenizer = CLIPTokenizer.from_pretrained(config["base_model"], subfolder="tokenizer")
    sequences = {artist: tokenizer.encode(token, add_special_tokens=False)
                 for artist, token in config["artists"].items()}
    unique = len({tuple(ids) for ids in sequences.values()}) == len(sequences) == 10
    report = {"base_model": config["base_model"], "tokenizer_class": type(tokenizer).__name__,
              "tokens": {artist: {"text": config["artists"][artist], "ids": ids,
                                  "pieces": tokenizer.convert_ids_to_tokens(ids)}
                         for artist, ids in sequences.items()},
              "unique_encodings": unique,
              "note": "Token sequences are pseudonymous, not necessarily single vocabulary tokens. Image efficacy requires GPU validation."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not unique:
        raise SystemExit("Token collision; revise the registry before training")


if __name__ == "__main__":
    main()
