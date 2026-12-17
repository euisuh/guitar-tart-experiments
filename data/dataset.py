import warnings
import torch
from torch.utils.data import Dataset
import soundfile as sf
import librosa
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Callable

TECHNIQUE_CLASSES = ["bend", "harmonic", "palm_mute", "pinch_harmonic", "vibrato", "clean"]
LABEL2IDX: Dict[str, int] = {t: i for i, t in enumerate(TECHNIQUE_CLASSES)}
IDX2LABEL: Dict[int, str] = {i: t for t, i in LABEL2IDX.items()}


class GuitarTECHSDataset(Dataset):
    """
    PyTorch Dataset for Guitar-TECHS technique classification.
    CSV schema: audio_path, start_sec, end_sec, technique, channel
    Returns: (waveform, label, metadata) where waveform shape is (segment_samples,)
    """

    def __init__(
        self,
        annotations_csv: str,
        sample_rate: int = 24000,
        segment_length: float = 10.0,
        transform: Optional[Callable] = None,
        row_indices: Optional[List[int]] = None,
    ):
        df = pd.read_csv(annotations_csv)
        df = df[df["technique"].isin(TECHNIQUE_CLASSES)].reset_index(drop=True)
        if row_indices is not None:
            df = df.iloc[row_indices].reset_index(drop=True)
        self.df = df
        self.sample_rate = sample_rate
        self.segment_samples = int(segment_length * sample_rate)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        row = self.df.iloc[idx]
        technique = row["technique"]
        label = LABEL2IDX[technique]

        waveform = self._load_segment(
            str(row["audio_path"]),
            float(row["start_sec"]),
            float(row["end_sec"]),
        )

        if self.transform is not None:
            waveform = self.transform(waveform)

        metadata = {
            "audio_path": str(row["audio_path"]),
            "technique": technique,
            "start_sec": float(row["start_sec"]),
            "end_sec": float(row["end_sec"]),
        }
        return waveform, label, metadata

    def _load_segment(self, audio_path: str, start_sec: float, end_sec: float) -> torch.Tensor:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)

        # Mono: average channels if stereo
        if data.ndim > 1:
            data = data.mean(axis=1)

        # Slice to requested segment
        frame_offset = int(start_sec * sr)
        num_frames = int((end_sec - start_sec) * sr)
        data = data[frame_offset: frame_offset + num_frames]

        # Resample with librosa's polyphase resampler (proper anti-aliasing)
        if sr != self.sample_rate:
            data = librosa.resample(data, orig_sr=sr, target_sr=self.sample_rate)

        waveform = torch.from_numpy(data.copy())

        # Truncate or pad to segment_samples
        length = waveform.shape[0]
        if length < self.segment_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.segment_samples - length))
        else:
            waveform = waveform[:self.segment_samples]

        return waveform  # (segment_samples,)

    def class_weights(self) -> torch.Tensor:
        counts = self.df["technique"].value_counts()
        total = len(self.df)
        weights = torch.ones(len(TECHNIQUE_CLASSES))
        for i, cls_name in enumerate(TECHNIQUE_CLASSES):
            n = counts.get(cls_name, 1)
            weights[i] = total / (len(TECHNIQUE_CLASSES) * n)
        return weights

    @classmethod
    def train_val_split(
        cls,
        annotations_csv: str,
        train_ratio: float = 0.8,
        seed: int = 42,
        split_by_musician: bool = False,
        val_transform: Optional[Callable] = None,
        **kwargs,
    ) -> Tuple["GuitarTECHSDataset", "GuitarTECHSDataset"]:
        """
        split_by_musician=True: P1 recordings -> train, P2 -> val (same split as
            MelDataset). The random split below is leaky: 10 s windows with a 1 s
            hop overlap, so near-identical audio lands in both train and val.
        `transform` (in kwargs) applies to train only; val uses `val_transform`.
        """
        df = pd.read_csv(annotations_csv)
        df = df[df["technique"].isin(TECHNIQUE_CLASSES)].reset_index(drop=True)
        kwargs = dict(kwargs)
        train_transform = kwargs.pop("transform", None)

        if split_by_musician:
            musician = df["audio_path"].apply(_musician_from_path)
            n_unknown = int((musician == "unknown").sum())
            if n_unknown:
                warnings.warn(f"{n_unknown} rows have no P1_/P2_ folder in audio_path; "
                              "they are left out of both splits")
            train_indices = df.index[musician == "P1"].tolist()
            val_indices = df.index[musician == "P2"].tolist()
            if not train_indices or not val_indices:
                raise ValueError(f"musician split needs P1 and P2 rows; got "
                                 f"{len(train_indices)} P1 / {len(val_indices)} P2")
            return (
                cls(annotations_csv, row_indices=train_indices, transform=train_transform, **kwargs),
                cls(annotations_csv, row_indices=val_indices, transform=val_transform, **kwargs),
            )

        rng = np.random.RandomState(seed)
        all_indices = df.index.tolist()
        rng.shuffle(all_indices)

        # Try stratified split; fall back to global split if any class has too few samples
        train_indices: List[int] = []
        val_indices: List[int] = []

        for technique in TECHNIQUE_CLASSES:
            idxs = df.index[df["technique"] == technique].tolist()
            rng.shuffle(idxs)
            if len(idxs) >= 2:
                n_train = max(1, int(len(idxs) * train_ratio))
                train_indices.extend(idxs[:n_train])
                val_indices.extend(idxs[n_train:])
            else:
                # Only 1 sample for this class — assign to train, handle below
                train_indices.extend(idxs)

        # Guarantee at least 1 val sample: move last train item to val if val is empty
        if len(val_indices) == 0 and len(train_indices) >= 2:
            val_indices.append(train_indices.pop())

        train_ds = cls(annotations_csv, row_indices=train_indices, transform=train_transform, **kwargs)
        val_ds = cls(annotations_csv, row_indices=val_indices, transform=val_transform, **kwargs)
        return train_ds, val_ds


def _musician_from_path(audio_path: str) -> str:
    """P1/P2 from the extracted folder name, e.g. .../P1_techniques/audio/...

    Scans from the file upwards and needs the "P1_"/"P2_" prefix, so a parent
    directory that merely starts with "P1"/"P2" (e.g. /data/P2P/...) can't
    decide the split.
    """
    for part in reversed(Path(audio_path).parts[:-1]):
        if part.startswith("P1_"):
            return "P1"
        if part.startswith("P2_"):
            return "P2"
    return "unknown"
