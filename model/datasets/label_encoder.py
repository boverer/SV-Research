"""Persistent, namespaced speaker labels for supervised SV."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from dataset.manifest import ManifestRow


def speaker_key(row: ManifestRow) -> tuple[str, str]:
    return row["dataset_id"], row["speaker_id"]


@dataclass
class SpeakerLabelEncoder:
    speakers: tuple[tuple[str, str], ...]
    scope: str

    def __post_init__(self) -> None:
        if self.scope not in ("train", "development_only"):
            raise ValueError(f"Unknown speaker mapping scope: {self.scope}")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("Speaker mapping must contain distinct identities")
        self.labels = {key: index for index, key in enumerate(self.speakers)}

    @classmethod
    def fit(
        cls, rows: Sequence[ManifestRow], *, development_only: bool = False
    ) -> "SpeakerLabelEncoder":
        if not development_only and any(row["split"] != "train" for row in rows):
            raise ValueError("Formal speaker labels can only be fit on the train split")
        scope = "development_only" if development_only else "train"
        return cls(tuple(sorted({speaker_key(row) for row in rows})), scope)

    @classmethod
    def load(cls, path: Path) -> "SpeakerLabelEncoder":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(payload.get("speakers"), list):
            raise ValueError(f"Invalid speaker mapping: {path}")
        for item in payload["speakers"]:
            if not isinstance(item, list) or len(item) != 2 or not all(
                isinstance(part, str) and part.strip() for part in item
            ):
                raise ValueError(f"Invalid speaker identity in {path}: {item!r}")
        return cls(tuple(tuple(item) for item in payload["speakers"]), payload.get("scope"))

    def save(self, path: Path) -> None:
        with path.open("x", encoding="utf-8") as target:
            json.dump({"scope": self.scope, "speakers": self.speakers}, target,
                      ensure_ascii=False, indent=2)
            target.write("\n")

    def __len__(self) -> int:
        return len(self.speakers)

    def encode(self, row: ManifestRow, speed_index: int = 0) -> int:
        return self.labels[speaker_key(row)] + len(self) * speed_index
