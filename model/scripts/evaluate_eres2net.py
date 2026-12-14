"""Extract and score ERes2Net embeddings against a prebuilt Trial file."""

import argparse
import json
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[2]))

from model.config import config_path, experiment_path, read_config
from model.datasets.speaker_dataset import SpeakerDataset
from model.evaluation.verification import (
    extract_embeddings, load_embedding_model, read_embeddings, read_trials, score_trials,
    write_embeddings,
)


def _check_development_source(metadata: Path, purpose: str) -> None:
    if metadata.is_file():
        data = read_config(metadata)
        if "development_only" in (data.get("purpose"), data.get("scope")):
            if purpose != "development_only":
                raise ValueError("Development artifacts require purpose=development_only")


def evaluate(config_file: Path, stage: str) -> None:
    cfg = read_config(config_file)
    purpose = cfg.get("purpose", "evaluation")
    if purpose not in ("evaluation", "development_only"):
        raise ValueError("Evaluation purpose must be evaluation or development_only")
    evaluation = cfg["evaluation"]
    trials = read_trials(config_path(config_file, evaluation["trial"]))
    run = experiment_path(config_file, cfg["run_dir"])
    if run.exists() or run.is_symlink():
        raise FileExistsError(f"Evaluation output directory already exists: {run}")

    if stage == "score":
        embedding_dir = config_path(config_file, evaluation["embedding_dir"])
        _check_development_source(embedding_dir / "run.json", purpose)
        _check_development_source(embedding_dir / "smoke_result.json", purpose)
        _check_development_source(embedding_dir / "speaker_mapping.json", purpose)
        embeddings = read_embeddings(embedding_dir)
    else:
        data = cfg["data"]
        recipe = read_config(config_path(config_file, cfg["recipe"]))
        dataset = SpeakerDataset(
            config_path(config_file, data["manifest"]), config_path(config_file, data["audio_root"]),
            dataset_id=data["dataset_id"], split=data["split"], mode="eval",
            decoder=evaluation.get("decoder", "torchaudio"), mel_bins=recipe["model"]["feat_dim"],
        )
        device = torch.device(evaluation.get("device", "cpu"))
        checkpoint = config_path(config_file, evaluation["checkpoint"])
        _check_development_source(checkpoint.parent / "CKPT.yaml", purpose)
        network = load_embedding_model(recipe, checkpoint, device)
        embeddings = extract_embeddings(dataset, network, device,
                                        {key for a, b, _ in trials for key in (a, b)})

    if stage != "extract":
        costs = {key: evaluation[key] for key in ("p_target", "c_miss", "c_fa") if key in evaluation}
        scores, metrics = score_trials(trials, embeddings, **costs)
        metrics["purpose"] = purpose
    run.mkdir(parents=True, exist_ok=False)
    provenance = {"purpose": purpose, "stage": stage, "config": str(config_file.resolve())}
    (run / "run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if stage != "score":
        write_embeddings(run, embeddings)
    if stage != "extract":
        with (run / "trial.score").open("x", encoding="utf-8", newline="\n") as target:
            for (first, second, label), score in zip(trials, scores):
                target.write(f"{first} {second} {label} {score:.9g}\n")
        (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("extract", "score", "all"), default="all")
    args = parser.parse_args()
    try:
        evaluate(args.config, args.stage)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
