"""Episode-aware statistics for both per-episode and packed LeRobot parquet files."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd


def iter_episode_tables(parquet_paths, episode_limit=None, episode_ids=None):
    """Yield complete, ordered episodes, including episodes split across adjacent files."""
    pending_id, pending = None, []
    completed = set()
    for path in sorted(map(Path, parquet_paths)):
        table = pd.read_parquet(path)
        if "episode_index" in table:
            groups = table.groupby("episode_index", sort=False)
        else:
            match = re.search(r"episode_(\d+)\.parquet$", path.name)
            episode_id = int(match.group(1)) if match else None
            if episode_id is None and (episode_limit is not None or episode_ids is not None):
                raise ValueError(f"Cannot select episodes without episode_index: {path}")
            groups = [(episode_id if episode_id is not None else str(path), table)]
        for episode_id, frame in groups:
            if episode_ids is not None and episode_id not in episode_ids:
                continue
            if episode_ids is None and episode_limit is not None and episode_id >= episode_limit:
                continue
            if pending and episode_id != pending_id:
                yield _ordered_episode(pending, pending_id)
                completed.add(pending_id)
                pending = []
            if episode_id in completed:
                raise ValueError(f"Episode {episode_id} reappears in non-adjacent parquet groups")
            pending_id = episode_id
            pending.append(frame)
    if pending:
        yield _ordered_episode(pending, pending_id)


def _ordered_episode(parts, episode_id):
    table = pd.concat(parts, ignore_index=True)
    if "frame_index" in table:
        table = table.sort_values("frame_index", kind="stable").reset_index(drop=True)
        frames = table["frame_index"].to_numpy()
        if len(frames) and not np.array_equal(frames, np.arange(len(frames))):
            raise ValueError(f"Episode {episode_id} has missing or duplicate frame indices")
    return table


class DiskArrayStatistics:
    """Exact quantiles on temporary storage; moments are accumulated in bounded batches."""

    def __enter__(self):
        self.file = tempfile.TemporaryFile()
        self.count = 0
        return self

    def __exit__(self, *args):
        self.file.close()

    def add(self, values):
        values = np.asarray(values, dtype=np.float32).reshape(-1, values.shape[-1])
        if not len(values):
            return
        if not np.isfinite(values).all():
            raise ValueError("Non-finite action values in normalization data")
        mean = np.mean(values, axis=0, dtype=np.float64)
        m2 = np.var(values, axis=0, dtype=np.float64) * len(values)
        if not self.count:
            self.mean, self.m2 = mean, m2
            self.minimum, self.maximum = values.min(axis=0), values.max(axis=0)
        else:
            delta = mean - self.mean
            total = self.count + len(values)
            self.m2 += m2 + delta**2 * self.count * len(values) / total
            self.mean += delta * len(values) / total
            self.minimum = np.minimum(self.minimum, values.min(axis=0))
            self.maximum = np.maximum(self.maximum, values.max(axis=0))
        self.count += len(values)
        values.tofile(self.file)

    def result(self):
        if not self.count:
            raise ValueError("No selected action windows for normalization")
        self.file.flush()
        values = np.memmap(self.file, dtype=np.float32, mode="r", shape=(self.count, len(self.mean)))
        try:
            quantiles = np.stack([np.quantile(values[:, i], [0.01, 0.99]) for i in range(len(self.mean))], axis=1)
        finally:
            del values
        return {
            "mean": self.mean.tolist(), "std": np.sqrt(self.m2 / self.count).tolist(),
            "min": self.minimum.tolist(), "max": self.maximum.tolist(),
            "q01": quantiles[0].tolist(), "q99": quantiles[1].tolist(),
        }


def _take_padded(values, indices, strategy):
    result = values[np.clip(indices, 0, len(values) - 1)].copy()
    if strategy == "zero":
        result[(indices < 0) | (indices >= len(values))] = 0
    elif strategy != "first_last":
        raise ValueError(f"Unknown padding strategy: {strategy}")
    return result


def relative_action_statistics(episodes, column_slices, action_indices, state_indices, valid_bases):
    """Match the loader: pad within an episode, then subtract its current raw state."""
    action_indices = np.asarray(action_indices)
    state_offset = int(state_indices[0])
    with ExitStack() as stack:
        accumulators = {key: stack.enter_context(DiskArrayStatistics()) for key in column_slices}
        for episode in episodes:
            bases = np.asarray(list(valid_bases(len(episode))), dtype=np.int64)
            for column, slices in column_slices.items():
                actions = np.stack(episode[column].to_numpy()).astype(np.float32)
                states = {key: np.stack(episode[key].to_numpy()).astype(np.float32) for _, key, _, _, _ in slices}
                for start in range(0, len(bases), 1024):
                    batch = bases[start:start + 1024]
                    chunks = _take_padded(actions, batch[:, None] + action_indices, slices[0][3])
                    for (a0, a1), state_key, (s0, s1), _, state_padding in slices:
                        anchors = _take_padded(states[state_key][:, s0:s1], batch + state_offset, state_padding)
                        chunks[..., a0:a1] -= anchors[:, None, :]
                    accumulators[column].add(chunks)
        return {key: value.result() for key, value in accumulators.items()}
