"""Train a never-saw-target REFERENCE LoRA with the ORIGINAL recipe."""

from __future__ import annotations

import sys

from train_original_lora import main


if __name__ == "__main__":
    if "--exclude-artist" not in sys.argv:
        raise SystemExit("REFERENCE training requires --exclude-artist")
    main()
