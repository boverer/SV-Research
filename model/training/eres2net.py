"""Wire the Manifest dataset into the official ERes2Net training loop."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler

from model.config import config_path, experiment_path, read_config
from model.datasets.label_encoder import SpeakerLabelEncoder
from model.datasets.speaker_dataset import SpeakerDataset
from model.upstream import use_speakerlab

use_speakerlab()
from speakerlab.bin.train import train as train_epoch
from speakerlab.loss.margin_loss import ArcMarginLoss
from speakerlab.models.campplus.classifier import CosineClassifier
from speakerlab.models.eres2net.ERes2Net import ERes2Net
from speakerlab.process.scheduler import MarginScheduler, WarmupCosineScheduler
from speakerlab.utils.checkpoint import Checkpointer
from speakerlab.utils.epoch import EpochCounter, EpochLogger
from speakerlab.utils.utils import get_logger, set_seed


def build_stack(recipe: dict, num_classes: int, device: torch.device):
    """Construct the upstream backbone, cosine head, and margin loss."""
    embedding = ERes2Net(**recipe["model"])
    classifier = CosineClassifier(input_dim=recipe["model"]["embedding_size"],
                                  out_neurons=num_classes)
    model = nn.Sequential(embedding, classifier).to(device)
    return model, ArcMarginLoss(**recipe["loss"]).to(device)


class OptimizerState:
    """Use the official checkpointer hooks with rank-local optimizer loading."""

    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer

    def save(self, path: Path) -> None:
        torch.save(self.optimizer.state_dict(), path)

    def load(self, path: Path, device=None) -> None:
        self.optimizer.load_state_dict(torch.load(path, map_location=device, weights_only=True))


def make_checkpointer(run: Path, model: nn.Sequential, optimizer, epochs) -> Checkpointer:
    return Checkpointer(run / "models", {
        "embedding_model": model[0],
        "classifier": model[1],
        "epoch_counter": epochs,
        "optimizer": OptimizerState(optimizer),
    })


def run_training(config_file: Path, *, resume: bool = False) -> None:
    """Prepare the batch stream and run upstream CUDA epochs with provenance."""
    cfg = read_config(config_file)
    data = cfg["data"]
    if cfg.get("purpose") != "train" or data.get("split") != "train":
        raise ValueError("Formal training requires purpose=train and data.split=train")
    recipe = read_config(config_path(config_file, cfg["recipe"]))
    settings = recipe["training"]
    run = experiment_path(config_file, cfg["run_dir"])
    manifest = config_path(config_file, data["manifest"])
    encoder = SpeakerLabelEncoder.load(run / "speaker_mapping.json") if resume else None
    if encoder is not None and encoder.scope != "train":
        raise ValueError("Formal training cannot resume a development_only mapping")
    if not manifest.is_file():
        raise FileNotFoundError(f"Formal train manifest is missing: {manifest}")
    if not torch.cuda.is_available():
        raise RuntimeError("The upstream training loop requires CUDA; use the development test on CPU")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if settings["batch_size"] % world or settings["batch_size"] // world < 2:
        raise ValueError("Global batch size must divide evenly and provide at least two samples per rank")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    set_seed(settings["seed"] + rank)

    dataset = SpeakerDataset(
        manifest, config_path(config_file, data["audio_root"]), dataset_id=data.get("dataset_id"),
        split=data["split"], encoder=encoder, wav_len=settings["wav_len"],
        mel_bins=recipe["model"]["feat_dim"], speed_perturb=settings["speed_perturb"],
        aug_prob=settings["aug_prob"],
        noise=config_path(config_file, data["noise"]) if settings["aug_prob"] else None,
        reverb=config_path(config_file, data["reverb"]) if settings["aug_prob"] else None,
    )
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=settings["seed"])
    loader = DataLoader(dataset, batch_size=settings["batch_size"] // world, sampler=sampler,
                        num_workers=settings["num_workers"], pin_memory=True, drop_last=True)
    if not len(loader):
        raise ValueError("The selected training data does not yield a complete batch")

    provenance = {
        "purpose": "train", "recipe": recipe, "data": data, "world_size": world,
        "config_directory": str(config_file.resolve().parent),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    if resume:
        if read_config(run / "run.yaml") != provenance:
            raise ValueError("Run configuration or training manifest differs from its checkpoint provenance")
        if not any((run / "models").glob("CKPT-*/CKPT.yaml")):
            raise FileNotFoundError(f"No training checkpoint in {run / 'models'}")
    elif rank == 0:
        run.mkdir(parents=True, exist_ok=False)
        dataset.encoder.save(run / "speaker_mapping.json")
        (run / "run.yaml").write_text(yaml.safe_dump(provenance, sort_keys=False), encoding="utf-8")

    if world > 1:
        dist.init_process_group("nccl")
    try:
        if world > 1:
            dist.barrier()
        model, loss = build_stack(recipe, dataset.num_classes, device)
        optimizer = torch.optim.SGD(model.parameters(), **recipe["optimizer"])
        lr = WarmupCosineScheduler(
            optimizer, settings["min_lr"], recipe["optimizer"]["lr"], settings["warmup_epoch"],
            settings["num_epochs"], len(loader),
        )
        margin = MarginScheduler(loss, step_per_epoch=len(loader), **settings["margin_schedule"])
        epochs = EpochCounter(settings["num_epochs"])
        checkpointer = make_checkpointer(run, model, optimizer, epochs)
        if resume:
            checkpointer.recover_if_possible(device=device)
        engine = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank]) if world > 1 else model
        logger = get_logger(str(run / "train.log") if rank == 0 else None)
        epoch_logger = EpochLogger(str(run / "train_epoch.log"))
        for epoch in epochs:
            sampler.set_epoch(epoch)
            stats = train_epoch(loader, engine, loss, optimizer, epoch, lr, margin, logger,
                                SimpleNamespace(log_batch_freq=settings["log_batch_freq"]), rank)
            if rank == 0:
                epoch_logger.log_stats({"epoch": epoch}, stats)
                if epoch % settings["save_epoch_freq"] == 0 or epoch == settings["num_epochs"]:
                    checkpointer.save_checkpoint(meta={"purpose": "train"}, epoch=epoch)
            if world > 1:
                dist.barrier()
    finally:
        if world > 1:
            dist.destroy_process_group()
