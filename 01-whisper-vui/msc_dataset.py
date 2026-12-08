"""Dataset wrapper for the Mini Speech Commands keyword subset.

Exploratory artifact from Work 1: it was used to prototype the training
pipeline that stage 02 later implemented. It is not imported by
``hygrometer.py`` and is kept for provenance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchaudio
from torch.utils.data import Dataset


class MSCDataset(Dataset):
    """Load ``<keyword>_<index>.wav`` files and map the prefix to a class index."""

    def __init__(self, folder: str | Path, classes: list[str]) -> None:
        self.classes = classes
        self.label_to_index = {label: index for index, label in enumerate(classes)}
        self.samples: list[dict[str, str]] = []

        for audio_path in Path(folder).rglob("*.wav"):
            label_text = audio_path.name.split("_")[0]
            if label_text not in self.label_to_index:
                continue
            self.samples.append({"file_path": str(audio_path), "label_text": label_text})

    def __len__(self) -> int:
        return len(self.samples)

    def label_to_int(self, label_name: str) -> int:
        """Return the class index, or -1 when the label is unknown."""
        return self.label_to_index.get(label_name, -1)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        waveform, sampling_rate = torchaudio.load(sample["file_path"])
        return {
            "x": waveform,
            "sampling_rate": sampling_rate,
            "label": self.label_to_int(sample["label_text"]),
        }
