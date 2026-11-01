"""Generate slide-ready figures solely from recorded, labelled evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(directory: Path, name: str) -> dict:
    return json.loads((directory / name).read_text())


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    uce = load(a.results_dir, "van_gogh_v2_retention_diagnostic.json")
    modular = load(a.results_dir, "modular_van_gogh_700_vs_2400_comparison.json")
    names = ("claude-monet", "rembrandt", "salvador-dali")
    values = [uce["retained_artist_probability_ratios"][name] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(["Monet", "Rembrandt", "Dali"], values, color=["#4c78a8", "#e45756", "#e45756"])
    ax.axhline(.70, color="#333", linestyle="--", label="Pilot retention threshold 0.70")
    ax.set_ylim(0, 1.02); ax.set_ylabel("UNLEARNED / ORIGINAL artist-probe probability")
    ax.set_title("UCE v2: retained-style proxy after Van Gogh edit")
    ax.legend(frameon=False, loc="upper right")
    for bar, value in zip(bars, values): ax.text(bar.get_x()+bar.get_width()/2, value+.02, f"{value:.3f}", ha="center")
    fig.text(.12, -.02, f"Generated images; real-WikiArt classifier proxy. Picasso omitted: ORIGINAL baseline probability {uce['picasso_original_probability']:.3f}.", fontsize=8)
    save(fig, a.output_dir / "uce_retention_proxy.png")

    metrics = modular["adapter_700"], modular["adapter_2400"]
    baseline = modular["base"]
    x = np.arange(2); width = .24
    fig, ax = plt.subplots(figsize=(8, 4.2))
    base = [baseline["txt2img_artist_probe_probability"], baseline["img2img_artist_probe_probability"]]
    ax.bar(x-width, base, width, label="BASE", color="#777")
    ax.bar(x, [m[f"{mode}_artist_probe_probability"] for mode, m in (("txt2img", metrics[0]), ("img2img", metrics[0]))], width, label="Adapter 700", color="#4c78a8")
    ax.bar(x+width, [m[f"{mode}_artist_probe_probability"] for mode, m in (("txt2img", metrics[1]), ("img2img", metrics[1]))], width, label="Adapter 2400", color="#f2a541")
    ax.set_xticks(x, ["Text to image", "Image to image"])
    ax.set_ylabel("Van Gogh artist-probe probability")
    ax.set_title("Modular pilot: style-probe signal, n=2 per cell")
    ax.legend(frameon=False)
    fig.text(.12, -.02, "Exploratory generated-image scores; no confidence interval or forgetting conclusion.", fontsize=8)
    save(fig, a.output_dir / "modular_artist_probe.png")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label, key, color in (("BASE", None, "#777"), ("Adapter 700", metrics[0], "#4c78a8"), ("Adapter 2400", metrics[1], "#f2a541")):
        vals = [baseline["txt2img_clip_artist_margin"], baseline["img2img_clip_artist_margin"]] if key is None else [key["txt2img_clip_artist_margin"], key["img2img_clip_artist_margin"]]
        offset = {"BASE": -width, "Adapter 700": 0, "Adapter 2400": width}[label]
        ax.bar(x+offset, vals, width, label=label, color=color)
    ax.axhline(0, color="#333", linewidth=.8)
    ax.set_xticks(x, ["Text to image", "Image to image"])
    ax.set_ylabel("CLIP artist prompt minus generic prompt")
    ax.set_title("Modular pilot: artist-style margin, n=2 per cell")
    ax.legend(frameon=False)
    fig.text(.12, -.02, "All observed margins are negative; these are prompt-similarity proxies.", fontsize=8)
    save(fig, a.output_dir / "modular_clip_margin.png")

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    content = [baseline["img2img_dino_input_cosine"], metrics[0]["img2img_dino_input_cosine"], metrics[1]["img2img_dino_input_cosine"]]
    bars = ax.bar(["BASE", "Adapter 700", "Adapter 2400"], content, color=["#777", "#4c78a8", "#f2a541"])
    ax.set_ylim(0, 0.75); ax.set_ylabel("DINO output/input cosine")
    ax.set_title("Astronaut content similarity, n=2 per variant")
    for bar, value in zip(bars, content): ax.text(bar.get_x()+bar.get_width()/2, value+.01, f"{value:.3f}", ha="center")
    fig.text(.12, -.02, "Broad embedding similarity; it does not guarantee preservation of facial details.", fontsize=8)
    save(fig, a.output_dir / "modular_content_similarity.png")
    print("Wrote four figures to", a.output_dir)


if __name__ == "__main__": main()
