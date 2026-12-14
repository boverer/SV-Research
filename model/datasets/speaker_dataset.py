"""Manifest-backed training examples and deterministic evaluation features."""

from pathlib import Path

import soundfile
import torch
import torchaudio
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from dataset.manifest import read_manifest, validate_audio_path
from model.datasets.label_encoder import SpeakerLabelEncoder, speaker_key
from model.upstream import use_speakerlab

use_speakerlab()
from speakerlab.process.processor import FBank, SpkVeriAug, WavReader


class SpeakerDataset(Dataset):
    """Training returns features and labels; evaluation returns features and utt IDs."""

    def __init__(
        self,
        manifest_path: Path,
        audio_root: Path,
        *,
        split: str,
        dataset_id: str | None = None,
        mode: str = "train",
        development_only: bool = False,
        encoder: SpeakerLabelEncoder | None = None,
        wav_len: float = 3.0,
        mel_bins: int = 80,
        decoder: str = "torchaudio",
        speed_perturb: bool = False,
        aug_prob: float = 0.0,
        noise: Path | None = None,
        reverb: Path | None = None,
    ) -> None:
        if mode not in ("train", "eval") or decoder not in ("torchaudio", "soundfile"):
            raise ValueError("Invalid dataset mode or audio decoder")
        if mode == "train" and split != "train" and not development_only:
            raise ValueError("Formal training requires split=train")
        if not 0 <= aug_prob <= 1 or wav_len <= 0 or mel_bins <= 0:
            raise ValueError("Invalid waveform duration, mel bins, or augmentation probability")
        if mode == "train" and decoder != "torchaudio":
            raise ValueError("Training uses the official torchaudio WavReader")
        if mode == "eval" and (speed_perturb or aug_prob):
            raise ValueError("Evaluation uses the full waveform without training augmentation")
        if speed_perturb and (decoder != "torchaudio" or not hasattr(torchaudio, "sox_effects")):
            raise ValueError("Official speed perturbation requires torchaudio with SoX effects")
        if aug_prob and (noise is None or reverb is None):
            raise ValueError("Official augmentation requires both noise and reverb SCP files")

        self.audio_root = audio_root.resolve(strict=True)
        if not self.audio_root.is_dir():
            raise ValueError(f"Audio root is not a directory: {self.audio_root}")
        self.records = [
            row for row in read_manifest(manifest_path)
            if row["split"] == split and (dataset_id is None or row["dataset_id"] == dataset_id)
        ]
        if not self.records:
            raise ValueError(f"No examples for split={split!r}, dataset_id={dataset_id!r}")
        if mode == "eval" and len({row["utt_id"] for row in self.records}) != len(self.records):
            raise ValueError("Evaluation utt_id values collide; select one dataset_id")

        self.mode = mode
        self.decoder = decoder
        self.sample_rate = 16000
        self.speed_perturb = speed_perturb
        self.reader = WavReader(self.sample_rate, wav_len, speed_perturb)
        self.fbank = FBank(mel_bins, self.sample_rate, mean_nor=True)
        self.augmentation = SpkVeriAug(aug_prob, noise, reverb) if aug_prob else None
        self.encoder = encoder
        if mode == "train":
            if self.encoder is None:
                self.encoder = SpeakerLabelEncoder.fit(self.records, development_only=development_only)
            expected_scope = "development_only" if development_only else "train"
            if self.encoder.scope != expected_scope:
                raise ValueError(f"Training labels require mapping scope={expected_scope!r}")
            if {speaker_key(row) for row in self.records} != self.encoder.labels.keys():
                raise ValueError("Speaker mapping identities differ from the selected training data")

    @property
    def num_classes(self) -> int:
        if self.encoder is None:
            raise ValueError("This dataset has no classification label space")
        return len(self.encoder) * (3 if self.speed_perturb else 1)

    def __len__(self) -> int:
        return len(self.records)

    def _decode(self, path: Path) -> tuple[Tensor, int]:
        if self.decoder == "soundfile":
            audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
            return torch.from_numpy(audio[:, 0].copy()), rate
        waveform, rate = torchaudio.load(str(path))
        return waveform[0], rate

    def __getitem__(self, index: int) -> tuple[Tensor, int | str]:
        row = self.records[index]
        relative = row["audio_path"]
        validate_audio_path(relative, audio_root=self.audio_root, check_exists=True)
        path = self.audio_root / relative.replace("\\", "/")
        if self.mode == "train":
            waveform, speed_index = self.reader(str(path))
        else:
            waveform, rate = self._decode(path)
            if waveform.numel() == 0:
                raise ValueError(f"Empty waveform: {path}")
            speed_index = 0
            if rate != self.sample_rate:
                waveform = torchaudio.functional.resample(waveform, rate, self.sample_rate)
            if waveform.numel() < 400:
                waveform = F.pad(waveform, (0, 400 - waveform.numel()))

        if self.augmentation is not None:
            waveform = self.augmentation(waveform)
        features = self.fbank(waveform)
        if self.mode == "eval":
            return features, row["utt_id"]
        return features, self.encoder.encode(row, speed_index)
