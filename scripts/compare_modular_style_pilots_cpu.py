"""Compare hash-tracked 700- and 2400-iteration style pilots on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifiable_unlearning.data.wikiart_subset import sha256_file


def compare(
    old_manifest: dict, new_manifest: dict, old_metrics: dict, new_metrics: dict,
) -> dict:
    """Require the same evaluation plan and report within-method changes."""
    if old_manifest["artist"] != new_manifest["artist"] or old_manifest["token"] != new_manifest["token"]:
        raise ValueError("Pilot artist or pseudonymous token changed")
    if old_manifest["content_pixels_sha256"] != new_manifest["content_pixels_sha256"]:
        raise ValueError("Input content image changed")
    def indexed(manifest: dict) -> dict[tuple[str, str, int], dict]:
        return {(item["variant"], item["mode"], int(item["seed"])): item
                for item in manifest["outputs"]}
    old, new = indexed(old_manifest), indexed(new_manifest)
    if len(old) != len(new) or set(old) != set(new) or len(old) != 8:
        raise ValueError("Pilot image plans are not paired")
    for key in old:
        if old[key]["prompt"] != new[key]["prompt"]:
            raise ValueError(f"Prompt changed for {key}")
    base_equal = all(old[key]["sha256"] == new[key]["sha256"] for key in old if key[0] == "BASE")
    if old_metrics["pilot_manifest_sha256"] != sha256_file(Path(old_metrics["_manifest_path"])):
        raise ValueError("700-iteration metrics do not match their manifest")
    if new_metrics["pilot_manifest_sha256"] != sha256_file(Path(new_metrics["_manifest_path"])):
        raise ValueError("2400-iteration metrics do not match their manifest")
    if old_metrics["adapter_sha256"] != old_manifest["adapter_sha256"] or new_metrics["adapter_sha256"] != new_manifest["adapter_sha256"]:
        raise ValueError("Metric report adapter hash mismatch")
    differences = {}
    for name, item in old_metrics["summary"].items():
        newer = new_metrics["summary"][name]
        if item["n_per_variant"] != 2 or newer["n_per_variant"] != 2:
            raise ValueError("Both pilots require two images per variant and mode")
        differences[name] = {
            "base_700": item["base_mean"], "base_2400": newer["base_mean"],
            "adapter_700": item["adapter_mean"], "adapter_2400": newer["adapter_mean"],
            "adapter_change": newer["adapter_mean"] - item["adapter_mean"],
            "adapter_minus_base_700": item["adapter_minus_base"],
            "adapter_minus_base_2400": newer["adapter_minus_base"],
            "n_per_variant": 2,
        }
    return {
        "status": "paired_style_pilot_comparison",
        "artist": old_manifest["artist"],
        "adapter_700_sha256": old_manifest["adapter_sha256"],
        "adapter_2400_sha256": new_manifest["adapter_sha256"],
        "base_images_byte_identical": base_equal,
        "summary": differences,
        "decision": "HUMAN_STYLE_QUALITY_REVIEW_REQUIRED",
        "limitations": ["Two seeds per mode; no confidence interval or forgetting claim.",
                        "The real-WikiArt classifier is an imperfect proxy on generated images.",
                        "If BASE hashes differ, numeric before/after comparison also reflects runtime variation."],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-700", type=Path, required=True)
    p.add_argument("--pilot-2400", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    old_path = a.pilot_700 / "pilot_manifest.json"
    new_path = a.pilot_2400 / "pilot_manifest.json"
    old = json.loads(old_path.read_text()); new = json.loads(new_path.read_text())
    first = json.loads((a.pilot_700 / "pilot_metrics_cpu.json").read_text())
    second = json.loads((a.pilot_2400 / "pilot_metrics_cpu.json").read_text())
    first["_manifest_path"] = str(old_path)
    second["_manifest_path"] = str(new_path)
    report = compare(old, new, first, second)
    report["pilot_700_manifest_sha256"] = sha256_file(old_path)
    report["pilot_2400_manifest_sha256"] = sha256_file(new_path)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
