"""Memory-mapped and HDF5 readers for time-dependent scalar fields."""

from bisect import bisect_right
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class FieldStore:
    """Expose a consistent [sample, frame, height, width] view."""

    def __init__(self, path, *, dataset_key="t0_fields/pressure", discard_tail=0):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Field data not found at {self.path}.")
        self.dataset_key = dataset_key
        self._handle = None
        self._file_index = None
        self.array = None
        self.is_numpy = self.path.is_file() and self.path.suffix.lower() == ".npy"
        if self.is_numpy:
            shape = np.load(self.path, mmap_mode="r", allow_pickle=False).shape
        else:
            self.files = sorted(
                file for file in self.path.glob("*") if file.suffix.lower() in {".h5", ".hdf5"}
            ) if self.path.is_dir() else [self.path]
            if not self.files:
                raise ValueError(f"No HDF5 files found in {self.path}")
            self.ends = []
            field_shape = None
            total = 0
            # Track cumulative sample counts to index all HDF5 files as one dataset.
            for file in self.files:
                with h5py.File(file, "r") as handle:
                    shape = handle[dataset_key].shape
                if len(shape) != 4 or (field_shape is not None and shape[1:] != field_shape):
                    raise ValueError(f"Inconsistent scalar field shape in {file}: {shape}")
                field_shape = shape[1:]
                total += shape[0]
                self.ends.append(total)
            shape = (total, *field_shape)
        if len(shape) != 4 or min(shape) < 1 or not 0 <= discard_tail < shape[1]:
            raise ValueError(f"Expected nonempty [N,T,H,W] in {path}, got {shape}")
        self.shape = (shape[0], shape[1] - discard_tail, *shape[2:])

    def __getstate__(self):
        # Each data loader worker opens its own file handles.
        return dict(vars(self), _handle=None, _file_index=None, array=None)

    def close(self):
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._file_index = None
        self.array = None

    def read(self, sample, start, count):
        if not 0 <= sample < self.shape[0] or count < 1 or not 0 <= start <= self.shape[1] - count:
            raise IndexError(f"Sample {sample}, frames [{start}, {start + count}) outside {self.shape}")
        frames = slice(start, start + count)
        if self.is_numpy:
            if self.array is None:
                self.array = np.load(self.path, mmap_mode="r", allow_pickle=False)
            values = self.array[sample, frames]
        else:
            file_index = bisect_right(self.ends, sample)
            if self._file_index != file_index:
                self.close()
                self._handle = h5py.File(self.files[file_index], "r")
                self._file_index = file_index
            offset = self.ends[file_index - 1] if file_index else 0
            values = self._handle[self.dataset_key][sample - offset, frames]
        return torch.from_numpy(np.array(values, dtype=np.float32, copy=True))


def selected_samples(sample_count, ranges=None, holdout=None):
    """Select inclusive index ranges with an optional tail holdout per complete block."""
    ranges = ranges if ranges is not None else [0, sample_count - 1]
    if len(ranges) % 2:
        raise ValueError("Training ranges require pairs of inclusive endpoints.")
    block, tail = holdout if holdout is not None else (1, 0)
    if not 0 <= tail < block:
        raise ValueError("Each holdout requires 0 <= count < block size.")
    indexes = []
    for start, stop in zip(ranges[::2], ranges[1::2]):
        if not 0 <= start <= stop < sample_count:
            raise ValueError(f"Training range [{start}, {stop}] is out of bounds.")
        # Apply the holdout only to complete blocks within each selected range.
        full_length = (stop - start + 1) // block * block
        indexes.extend(
            index for index in range(start, stop + 1)
            if index - start >= full_length or (index - start) % block < block - tail
        )
    if not indexes or len(set(indexes)) != len(indexes):
        raise ValueError("Training ranges must select a nonempty set without overlap.")
    return indexes


class FieldWindows(Dataset):
    """Return target windows and optional geometry masks."""

    def __init__(self, store, samples, frames, stride, geometry_path=None):
        self.store = store
        self.samples = samples
        self.frames = frames
        self.geometry_path = geometry_path
        self.geometry = None
        self.starts = range(0, store.shape[1] - frames + 1, stride)
        if not self.starts:
            raise ValueError(f"A {frames}-frame window does not fit in {store.shape[1]} frames.")
        if geometry_path is not None:
            read_geometry(geometry_path, store.shape)

    def __getstate__(self):
        return dict(vars(self), geometry=None)

    def __len__(self):
        return len(self.samples) * len(self.starts)

    def __getitem__(self, index):
        # Enumerate the temporal windows of each sample in chronological order.
        sample_offset, frame_offset = divmod(index, len(self.starts))
        sample = self.samples[sample_offset]
        start = self.starts[frame_offset]
        item = {"target": self.store.read(sample, start, self.frames)}
        if self.geometry_path is not None:
            if self.geometry is None:
                self.geometry = read_geometry(self.geometry_path, self.store.shape)
            item["geometry"] = torch.from_numpy(np.array(self.geometry[sample], dtype=np.float32, copy=True))
        return item


def read_geometry(path, field_shape):
    geometry = np.load(path, mmap_mode="r", allow_pickle=False)
    expected = (field_shape[0], *field_shape[2:])
    if geometry.shape != expected:
        raise ValueError(f"Geometry shape must be {expected}, got {geometry.shape}.")
    return geometry
