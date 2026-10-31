"""Fit deterministic CPU linear probes on real WikiArt train/held-out embeddings."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from verifiable_unlearning.data.wikiart_subset import sha256_file
from verifiable_unlearning.evaluation.artist_probe import (
    choose_probe,
    neighbour_pair_confusions,
    probe_passes,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/artist_probe.yaml"))
    parser.add_argument("--artists-config", type=Path, default=Path("configs/artists.final.yaml"))
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(args.config.read_text())
    artists_config: dict[str, Any] = yaml.safe_load(args.artists_config.read_text())
    embedding_report = json.loads((args.embedding_dir / "embedding_report.json").read_text())
    if embedding_report["status"] != "complete" or embedding_report["record_count"] != 1200:
        raise ValueError("Embedding extraction is incomplete")
    for name, item in embedding_report["artifacts"].items():
        if sha256_file(args.embedding_dir / item["file"]) != item["sha256"]:
            raise ValueError(f"Embedding artifact hash mismatch: {name}")
    records = [json.loads(line) for line in (args.embedding_dir / "records.jsonl").read_text().splitlines()]
    labels = [entry["id"] for entry in artists_config["artists"]]
    if set(record["artist_id"] for record in records) != set(labels):
        raise ValueError("Embedding artists differ from the approved ten")
    train_split, heldout_split = config["data"]["train_split"], config["data"]["heldout_split"]
    train_indices = np.array([i for i, record in enumerate(records) if record["split"] == train_split])
    heldout_indices = np.array([i for i, record in enumerate(records) if record["split"] == heldout_split])
    train_counts = Counter(records[i]["artist_id"] for i in train_indices)
    heldout_counts = Counter(records[i]["artist_id"] for i in heldout_indices)
    if set(train_counts.values()) != {100} or set(heldout_counts.values()) != {20}:
        raise ValueError("Expected exactly 100 train and 20 held-out images per artist")
    y_train = np.array([records[i]["artist_id"] for i in train_indices])
    y_test = np.array([records[i]["artist_id"] for i in heldout_indices])
    seed = int(config["run"]["seed"])
    thresholds = config["probe"]
    full_artists = list(artists_config["full_verification_artists"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, object]] = {}

    for kind in ("clip", "dino"):
        features = np.load(args.embedding_dir / f"features_{kind}.npy", mmap_mode="r")
        if features.shape != (1200, int(config["models"][kind]["dimension"])):
            raise ValueError(f"Unexpected {kind} feature matrix shape")
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed, solver="lbfgs")),
        ])
        search = GridSearchCV(
            pipeline, {"classifier__C": list(thresholds["c_values"])},
            scoring="f1_macro", cv=StratifiedKFold(int(thresholds["folds"]), shuffle=True, random_state=seed),
            n_jobs=-1, refit=True,
        )
        search.fit(np.asarray(features[train_indices]), y_train)
        predictions = search.predict(np.asarray(features[heldout_indices]))
        probabilities = search.predict_proba(np.asarray(features[heldout_indices]))
        classes = list(search.best_estimator_.named_steps["classifier"].classes_)
        matrix = confusion_matrix(y_test, predictions, labels=labels, normalize="true")
        report = classification_report(y_test, predictions, labels=labels, output_dict=True, zero_division=0)
        recalls = {label: float(report[label]["recall"]) for label in labels}
        pair_confusions = neighbour_pair_confusions(labels, matrix.tolist(), thresholds["neighbour_artists"])
        macro_f1 = float(f1_score(y_test, predictions, labels=labels, average="macro"))
        passed = probe_passes(
            macro_f1=macro_f1, recalls=recalls, full_artists=full_artists,
            pair_confusions=pair_confusions,
            macro_f1_min=float(thresholds["macro_f1_min"]),
            full_artist_recall_min=float(thresholds["full_artist_recall_min"]),
            neighbour_pair_confusion_max=float(thresholds["neighbour_pair_confusion_max"]),
        )
        model_path = args.output_dir / f"artist_probe_{kind}.joblib"
        joblib.dump(search.best_estimator_, model_path, compress=3)
        prediction_path = args.output_dir / f"heldout_predictions_{kind}.jsonl"
        rows = []
        for row_index, record_index in enumerate(heldout_indices):
            rows.append(json.dumps({
                "content_sha256": records[record_index]["content_sha256"],
                "true_artist": y_test[row_index], "predicted_artist": predictions[row_index],
                "probabilities": {artist: float(probabilities[row_index, classes.index(artist)]) for artist in labels},
            }))
        prediction_path.write_text("\n".join(rows) + "\n")
        results[kind] = {
            "macro_f1": macro_f1, "best_cv_macro_f1": float(search.best_score_),
            "best_c": float(search.best_params_["classifier__C"]),
            "per_artist_recall": recalls,
            "full_artist_recall_min_observed": min(recalls[artist] for artist in full_artists),
            "neighbour_pair_confusions": pair_confusions,
            "neighbour_pair_confusion_max_observed": max(pair_confusions.values()),
            "passes_threshold": passed, "labels": labels,
            "normalized_confusion": matrix.tolist(),
            "model_file": model_path.name, "model_sha256": sha256_file(model_path),
            "predictions_file": prediction_path.name, "predictions_sha256": sha256_file(prediction_path),
            "classification_report": report,
        }
        print(f"{kind}: macro-F1={macro_f1:.3f}, FULL recall min={results[kind]['full_artist_recall_min_observed']:.3f}, neighbour confusion max={results[kind]['neighbour_pair_confusion_max_observed']:.3f}, pass={passed}")
    selected, recommend_swap = choose_probe(results)
    final_report = {
        "status": "complete", "sample_counts": {"train": len(train_indices), "heldout": len(heldout_indices)},
        "thresholds": {key: thresholds[key] for key in ("macro_f1_min", "full_artist_recall_min", "neighbour_pair_confusion_max")},
        "results": results, "selected_probe": selected,
        "recommend_artist_swap": recommend_swap,
        "decision": "PROCEED_TO_GENERATION" if selected else "STOP_AND_CONFIRM_ARTIST_SWAP",
        "note": "Held-out real-subset separability gate; this is not a machine-unlearning result.",
    }
    (args.output_dir / "artist_probe_report.json").write_text(json.dumps(final_report, indent=2))
    print(json.dumps({"selected_probe": selected, "recommend_artist_swap": recommend_swap, "decision": final_report["decision"]}, indent=2))


if __name__ == "__main__":
    main()
