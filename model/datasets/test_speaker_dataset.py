"""Run one explicit development batch and verify ERes2Net interfaces."""

import argparse
import json
from pathlib import Path
from random import seed
from unittest.mock import patch
from tempfile import mkdtemp

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.config import config_path, experiment_path, read_config
from model.datasets.label_encoder import SpeakerLabelEncoder
from model.datasets.speaker_dataset import SpeakerDataset
from model.evaluation.verification import (
    extract_embeddings, load_embedding_model, read_embeddings, read_trials, score_trials,
    write_embeddings,
)
from model.training.eres2net import EpochCounter, build_stack, make_checkpointer, run_training


def verify(config_file: Path) -> None:
    cfg = read_config(config_file)
    if cfg.get("purpose") != "development_only":
        raise ValueError("The smoke test requires development_only configuration")
    try:
        run_training(config_file)
    except ValueError as error:
        assert "Formal training" in str(error)
    else:
        raise AssertionError("The formal entry accepted a development configuration")

    data = cfg["data"]
    recipe = read_config(config_path(config_file, cfg["recipe"]))
    paths = [config_path(config_file, data[key]) for key in ("manifest", "audio_root")]
    options = dict(split=data["split"], dataset_id=data["dataset_id"],
                   mel_bins=recipe["model"]["feat_dim"], wav_len=recipe["training"]["wav_len"])
    seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cpu")
    development = SpeakerDataset(*paths, **options, development_only=True)
    assert len(development) == 18782 and development.num_classes == 240
    base = experiment_path(config_file, cfg["run_dir"])
    base.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="smoke-", dir=base))
    development.encoder.save(run / "speaker_mapping.json")
    mapping = SpeakerLabelEncoder.load(run / "speaker_mapping.json")
    assert mapping.scope == "development_only" and mapping.labels == development.encoder.labels
    try:
        SpeakerDataset(*paths, **options, encoder=mapping)
    except ValueError as error:
        assert "train" in str(error)
    else:
        raise AssertionError("Formal dataset accepted test data")

    formal_rows = [{**row, "split": "train"} for row in development.records[:4]]
    with patch("model.datasets.speaker_dataset.read_manifest", return_value=formal_rows):
        try:
            SpeakerDataset(*paths, **{**options, "split": "train"}, encoder=mapping)
        except ValueError as error:
            assert "mapping scope='train'" in str(error)
        else:
            raise AssertionError("Formal dataset accepted a development_only label mapping")

    x, y = next(iter(DataLoader(development, batch_size=4)))
    assert tuple(x.shape) == (4, 298, 80) and y.dtype == torch.long
    assert torch.isfinite(x).all() and len(y) == 4
    network, criterion = build_stack(recipe, development.num_classes, device)
    optimizer = torch.optim.SGD(network.parameters(), **recipe["optimizer"])
    logits = network(x)
    loss = criterion(logits, y)
    assert logits.shape == (4, 240) and torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    grad = next(network.parameters()).grad
    assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)
    optimizer.step()
    epochs = EpochCounter(1)
    next(epochs)
    make_checkpointer(run, network, optimizer, epochs).save_checkpoint(
        meta={"purpose": "development_only"}, epoch=1
    )

    restored, _ = build_stack(recipe, development.num_classes, device)
    restored_optimizer = torch.optim.SGD(restored.parameters(), **recipe["optimizer"])
    restored_epochs = EpochCounter(1)
    make_checkpointer(run, restored, restored_optimizer, restored_epochs).recover_if_possible(device=device)
    assert restored_epochs.current == 1
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in network.state_dict().items())
    momentum = optimizer.state_dict()["state"]
    restored_momentum = restored_optimizer.state_dict()["state"]
    assert momentum.keys() == restored_momentum.keys() and momentum
    assert all(torch.equal(state["momentum_buffer"], restored_momentum[key]["momentum_buffer"])
               for key, state in momentum.items())

    evaluation = SpeakerDataset(*paths, **options, mode="eval")
    source_trials = read_trials(config_path(config_file, cfg["evaluation"]["trial"]))
    # Take existing pairs from each label. The smoke test builds no new protocol.
    trials = [next(item for item in source_trials if item[2] == label) for label in (0, 1)]
    backbone = load_embedding_model(
        recipe, run / "models/CKPT-EPOCH-1-00/embedding_model.ckpt", device
    )
    required = {key for a, b, _ in trials for key in (a, b)}
    embeddings = extract_embeddings(evaluation, backbone, device, required)
    assert all(vector.shape == (192,) and np.isfinite(vector).all() for vector in embeddings.values())
    write_embeddings(run, embeddings)
    scores, metrics = score_trials(trials, read_embeddings(run))
    assert np.isfinite(scores).all() and np.isfinite(metrics["eer_percent"]) and np.isfinite(metrics["min_dcf"])
    tied_vectors = {key: np.ones(2, dtype=np.float32) for key in required}
    _, tied_metrics = score_trials(trials, tied_vectors)
    assert tied_metrics["eer_percent"] == 50 and tied_metrics["min_dcf"] == 1
    result = {
        "purpose": "development_only", "manifest_rows": len(development),
        "speakers": len(mapping), "batch_shape": list(x.shape), "logits_shape": list(logits.shape),
        "loss": loss.item(), "checkpoint_restored": True, "optimizer_restored": True,
        "evaluation_embeddings": len(embeddings), "embedding_dimensions": 192,
        "evaluation_trial_pairs": len(trials), "run_dir": str(run),
    }
    (run / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    verify(parser.parse_args().config)
