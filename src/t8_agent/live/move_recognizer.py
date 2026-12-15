"""Live opponent-move recognizer: predicts incoming attacks from pose skeleton sequences.

Shared between training (``tools/train_move_recognizer.py``) and live inference
(``scripts/live_vision_play.py`` -> ``screen_full_move_observation`` features 50-55).

From the opponent's last ``WINDOW`` pose frames (normalized to its hips and body height,
mirrored so it always faces right, plus joint velocities, accelerations, and limb vectors),
the model predicts:
  * ``attacking`` (feature 50): whether an attack is incoming;
  * ``level`` (features 51-54): high, mid, low, or throw;
  * ``frames_to_hit`` (feature 55, scaled by /30): estimated frames until the first hit lands.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

WINDOW = 8
FPS = 60.0
LEVELS = ["high", "mid", "low", "throw"]
LEVEL_TO_INDEX = {name: index for index, name in enumerate(LEVELS)}
JOINTS = 17
# COCO limb bones: L/R upper arm, forearm, thigh, shin.
LIMB_BONES: tuple[tuple[int, int], ...] = (
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
)
SEQUENCE_CHANNELS = JOINTS * 3 + JOINTS * 2 + JOINTS * 2 + len(LIMB_BONES) * 2 + 3  # 138


def normalize(keypoints: np.ndarray, face_right: bool) -> np.ndarray:
    """(T, 17, 3) -> (T, 17, 3): x, y relative to the hip centre over the body height, mirrored
    to face right; confidence kept."""
    out = keypoints.astype(np.float32, copy=True)
    hips = out[:, [11, 12], :2].mean(axis=1, keepdims=True)
    top = out[:, :, 1].min(axis=1, keepdims=True)
    bottom = out[:, :, 1].max(axis=1, keepdims=True)
    height = np.maximum(bottom - top, 1.0)[:, :, None]
    out[:, :, :2] = (out[:, :, :2] - hips) / height
    if not face_right:
        out[:, :, 0] *= -1.0
    return out


def features(sequence: np.ndarray) -> np.ndarray:
    """Legacy flat MLP features: (WINDOW, 17, 3) normalized -> flat positions, confidences, velocities."""
    velocity = np.diff(sequence[:, :, :2], axis=0, prepend=sequence[:1, :, :2])
    return np.concatenate([sequence.reshape(-1), velocity.reshape(-1)]).astype(np.float32)


def sequence_features(keypoints: np.ndarray, face_right: bool = True) -> np.ndarray:
    """Temporal CNN features: raw (WINDOW, 17, 3) keypoints -> (138, WINDOW) per-frame channels:
    hip-centered positions+confidences (51), velocities (34), accelerations (34), limb vectors (16),
    and 3 root-motion channels relative to frame 0 (forward lunge, hip drop, height ratio)."""
    raw = keypoints.astype(np.float32, copy=False)
    hips = raw[:, [11, 12], :2].mean(axis=1)  # (T, 2)
    heights = np.maximum(raw[:, :, 1].max(axis=1) - raw[:, :, 1].min(axis=1), 1.0)  # (T,)
    ref_h = float(np.maximum(np.median(heights), 1.0))
    sign = 1.0 if face_right else -1.0
    root_dx = ((hips[:, 0] - hips[0, 0]) / ref_h) * sign
    root_dy = (hips[:, 1] - hips[0, 1]) / ref_h
    height_ratio = heights / ref_h
    root = np.stack([root_dx, root_dy, height_ratio], axis=1)  # (T, 3)

    sequence = normalize(raw, face_right=face_right)
    pos = sequence[:, :, :2]
    vel = np.diff(pos, axis=0, prepend=pos[:1])
    acc = np.diff(vel, axis=0, prepend=vel[:1])
    bones = np.stack([pos[:, dst] - pos[:, src] for src, dst in LIMB_BONES], axis=1)
    T = sequence.shape[0]
    per_frame = np.concatenate(
        [sequence.reshape(T, -1), vel.reshape(T, -1), acc.reshape(T, -1), bones.reshape(T, -1), root],
        axis=1,
    )
    return per_frame.T.astype(np.float32)


class Recognizer(nn.Module):
    """Legacy flat MLP recognizer (v1)."""

    def __init__(self, inputs: int, dropout: float = 0.0, hidden: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 128), nn.ReLU(), nn.Dropout(dropout),
        )
        self.attack = nn.Linear(128, 1)
        self.level = nn.Linear(128, len(LEVELS))
        self.timing = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.attack(h).squeeze(-1), self.level(h), self.timing(h).squeeze(-1)


class TemporalRecognizer(nn.Module):
    """Temporal 1D-CNN recognizer over (B, C, WINDOW) skeletal motion channels."""

    def __init__(self, channels: int = SEQUENCE_CHANNELS, dropout: float = 0.0, hidden: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )
        self.act = nn.GELU()
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attack = nn.Linear(128, 1)
        self.level = nn.Linear(128, len(LEVELS))
        self.timing = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.act(h + self.block(h))
        # Combine latest-frame representation (sharp timing/attack) with window mean (trajectory/level).
        pooled = torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=-1)
        z = self.head(pooled)
        return self.attack(z).squeeze(-1), self.level(z), self.timing(z).squeeze(-1)


@dataclass(frozen=True)
class MovePrediction:
    """Opponent-move prediction mapped directly to screen-observation features 50-55."""

    attacking: bool = False
    attack_prob: float = 0.0
    level: str | None = None
    level_probs: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    frames_to_hit: float = 0.0


class LiveMoveRecognizer:
    """Rolling-window CPU inference wrapper for ``models/move_recognizer.pt`` (both TCN and legacy MLP)."""

    def __init__(self, model_path: str | Path, *, threshold: float = 0.5) -> None:
        payload = torch.load(Path(model_path), map_location="cpu", weights_only=True)
        self.arch = str(payload.get("arch", "mlp"))
        self.window = int(payload.get("window", WINDOW))
        self.levels = list(payload.get("levels", LEVELS))
        self.threshold = float(threshold)
        self.mean = payload["mean"].detach().float().cpu()
        self.std = payload["std"].detach().float().cpu()
        state = payload["state"]
        if self.arch == "tcn":
            hidden = int(payload.get("hidden", state["stem.0.weight"].shape[0]))
            channels = int(payload.get("channels", payload.get("inputs", SEQUENCE_CHANNELS)))
            self.model: nn.Module = TemporalRecognizer(channels, dropout=0.0, hidden=hidden)
        else:
            hidden = int(payload.get("hidden", state["body.0.weight"].shape[0]))
            inputs = int(payload["inputs"])
            self.model = Recognizer(inputs, dropout=0.0, hidden=hidden)
        self.model.load_state_dict(state)
        self.model.eval()
        self._buffer: deque[np.ndarray] = deque(maxlen=self.window)

    def reset_round(self) -> None:
        self._buffer.clear()

    def update(self, keypoints: np.ndarray | None, *, face_right: bool) -> MovePrediction:
        """Pushes one opponent skeleton (17, 3) and returns the current MovePrediction."""
        if keypoints is None:
            return MovePrediction()
        arr = np.asarray(keypoints, dtype=np.float32)
        if arr.shape != (JOINTS, 3):
            return MovePrediction()
        if self.arch == "tcn":
            self._buffer.append(arr)
        else:
            self._buffer.append(normalize(arr[None, :, :], face_right=face_right)[0])
        if len(self._buffer) < self.window:
            return MovePrediction()
        seq = np.stack(list(self._buffer), axis=0)
        if self.arch == "tcn":
            feat = torch.from_numpy(sequence_features(seq, face_right=face_right))
            x = ((feat - self.mean[:, None]) / self.std[:, None]).unsqueeze(0)
        else:
            feat = torch.from_numpy(features(seq))
            x = ((feat - self.mean) / self.std).unsqueeze(0)
        with torch.no_grad():
            attack_logit, level_logits, timing_norm = self.model(x)
            attack_prob = float(torch.sigmoid(attack_logit[0]).item())
            probs_t = torch.softmax(level_logits[0], dim=-1)
            level_probs = tuple(float(v) for v in probs_t.tolist())
            attacking = attack_prob >= self.threshold
            level = self.levels[int(probs_t.argmax().item())] if attacking else None
            frames_to_hit = max(0.0, float(timing_norm[0].item()) * 30.0) if attacking else 0.0
        return MovePrediction(
            attacking=attacking,
            attack_prob=attack_prob,
            level=level,
            level_probs=(level_probs[0], level_probs[1], level_probs[2], level_probs[3]),
            frames_to_hit=frames_to_hit,
        )
