from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.compare_modular_style_pilots_cpu import compare
from verifiable_unlearning.data.wikiart_subset import sha256_file


class ModularPilotComparisonTests(unittest.TestCase):
    def test_requires_paired_plan_and_reports_adapter_change(self) -> None:
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("old.json", "new.json")]
            outputs = [{"variant": variant, "mode": mode, "seed": seed,
                        "prompt": mode + " zst01", "sha256": "base" if variant == "BASE" else "adapter"}
                       for variant in ("BASE", "ADAPTER") for mode in ("txt2img", "img2img") for seed in (1, 2)]
            old = {"artist": "vincent-van-gogh", "token": "zst01", "content_pixels_sha256": "content",
                   "adapter_sha256": "a" * 64, "outputs": outputs}
            new = json.loads(json.dumps(old)); new["adapter_sha256"] = "b" * 64
            for path, manifest in zip(paths, (old, new)):
                path.write_text(json.dumps(manifest))
            def metrics(path: Path, adapter: str, score: float) -> dict:
                return {"pilot_manifest_sha256": sha256_file(path), "_manifest_path": str(path),
                        "adapter_sha256": adapter, "summary": {"txt2img_artist_probe_probability":
                        {"base_mean": 0.1, "adapter_mean": score, "adapter_minus_base": score - 0.1,
                         "n_per_variant": 2}}}
            result = compare(old, new, metrics(paths[0], "a" * 64, 0.2), metrics(paths[1], "b" * 64, 0.3))
            self.assertTrue(result["base_images_byte_identical"])
            self.assertAlmostEqual(result["summary"]["txt2img_artist_probe_probability"]["adapter_change"], 0.1)
            new["outputs"][0]["prompt"] = "changed"
            with self.assertRaises(ValueError):
                compare(old, new, metrics(paths[0], "a" * 64, 0.2), metrics(paths[1], "b" * 64, 0.3))


if __name__ == "__main__":
    unittest.main()
