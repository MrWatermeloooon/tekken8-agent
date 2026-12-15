"""Trains the opponent-move recognizer on recorded pose sequences (scripts/record_move_dataset.py).

    python tools/train_move_recognizer.py [--data runs/move_dataset ...] [--arch tcn|mlp] [--epochs 40]

From a fighter's last WINDOW pose frames (normalized to its hips and size, mirrored so it always
faces right, plus joint velocities, accelerations, and limb vectors) it predicts what the screen
observation lacks, the simulator's opponent-move features: is an attack coming (50), at which
level (51-54: high, mid, low, throw), and in how many frames (55). Labels: the move starts at its
first clear motion after the input was sent (so controller and capture latency drop out); a hit
lands `startup` frames later; "attack coming" covers the move's start up to its first hit plus
its active frames. --data accepts one or more character folders or dataset roots (if the same
character/file appears in multiple roots, later roots win). About a fifth of the moves (by a fixed
hash of the move id, all their repetitions) are held out for the test, so the reported accuracy is
on moves the model never saw. Saves models/move_recognizer.pt and a report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from t8_agent.live.move_recognizer import (  # noqa: E402
    FPS, LEVELS, SEQUENCE_CHANNELS, WINDOW, Recognizer, TemporalRecognizer,
    features, normalize, sequence_features,
)

LEVEL_ALIASES = {
    "special_mid": "mid",
    "special_low": "low",
    "thh": "throw",
    "ubm": "mid",
}


def motion_onset(keypoints: np.ndarray, times: np.ndarray, sent_at: float) -> float | None:
    """The first time after the input was sent when the skeleton moves clearly (a joint shifts
    by more than 4% of the body height between frames), as the move's start."""
    normalized = normalize(keypoints, True)
    for index in range(1, len(times)):
        if times[index] < sent_at:
            continue
        shift = np.abs(normalized[index, :, :2] - normalized[index - 1, :, :2]).max()
        if shift > 0.04:
            return float(times[index - 1])
    return None


def held_out(stable_id: str) -> bool:
    """A fixed fifth of the moves (and of the non-attacks) form the test set."""
    return zlib.crc32(stable_id.encode("utf-8")) % 5 == 0


def collect_paths(roots: list[Path]) -> list[Path]:
    """Collects .npz files across one or more roots, deduplicating by (character, filename)."""
    by_key: dict[tuple[str, str], Path] = {}
    for root in roots:
        paths = sorted(root.glob("*.npz")) or sorted(root.glob("*/*.npz"))
        for path in paths:
            by_key[(path.parent.name, path.name)] = path
    return [by_key[key] for key in sorted(by_key)]


def load(roots: list[Path], arch: str = "tcn"):
    rows = {"train": [], "test": []}
    for path in collect_paths(roots):
        sample = np.load(path)
        labels = json.loads(str(sample["labels"]))
        times, p1 = sample["times"], sample["p1"]
        if len(times) < WINDOW + 2:
            continue
        # A non-attack is the same for everyone: tell them apart by character for the split.
        split_id = labels["stable_id"] if labels["attack"] else f"{path.parent.name}:{labels['stable_id']}"
        normalized = normalize(p1, True)  # P1 is on the left, facing right
        onset = motion_onset(p1, times, float(sample["sent_at"])) if labels["attack"] else None
        startup = labels.get("measured_startup") or labels.get("startup")
        levels = [level for level in (labels.get("hit_levels") or []) if level]
        first_level = levels[0] if levels else None
        level_index = LEVEL_ALIASES.get(first_level, first_level)
        for end in range(WINDOW, len(times) + 1):
            t = times[end - 1]
            attacking, level, frames_to_hit = 0.0, -1, 0.0
            if onset is not None and startup:
                elapsed = (t - onset) * FPS
                if 0.0 <= elapsed <= startup + 3:
                    attacking = 1.0
                    level = LEVELS.index(level_index) if level_index in LEVELS else -1
                    frames_to_hit = max(0.0, startup - elapsed)
            feat = (sequence_features(p1[end - WINDOW:end], face_right=True)
                    if arch == "tcn" else features(normalized[end - WINDOW:end]))
            rows["test" if held_out(split_id) else "train"].append((feat, attacking, level, frames_to_hit))
    return rows


def tensors(rows):
    x = torch.tensor(np.stack([r[0] for r in rows]), dtype=torch.float32)
    attack = torch.tensor([r[1] for r in rows], dtype=torch.float32)
    level = torch.tensor([r[2] for r in rows], dtype=torch.long)
    timing = torch.tensor([r[3] for r in rows], dtype=torch.float32)
    return x, attack, level, timing


def evaluate(model, x, attack, level, timing) -> dict:
    model.eval()
    with torch.no_grad():
        a, l, t = model(x)
    predicted = a > 0
    truth = attack > 0.5
    tp = int((predicted & truth).sum())
    fp = int((predicted & ~truth).sum())
    fn = int((~predicted & truth).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    mask = truth & (level >= 0)
    preds = l[mask].argmax(-1) if mask.any() else torch.empty(0, dtype=torch.long)
    truths = level[mask] if mask.any() else torch.empty(0, dtype=torch.long)
    level_acc = float((preds == truths).float().mean()) if mask.any() else float("nan")
    per_class: dict[str, float] = {}
    for idx, name in enumerate(LEVELS):
        cmask = truths == idx
        if cmask.any():
            per_class[name] = float((preds[cmask] == idx).float().mean())
    macro_acc = float(np.mean(list(per_class.values()))) if per_class else float("nan")
    timing_mae = float((t[truth] * 30 - timing[truth]).abs().mean()) if truth.any() else float("nan")
    return {
        "windows": len(x),
        "attack_precision": precision,
        "attack_recall": recall,
        "attack_f1": f1,
        "level_accuracy": level_acc,
        "level_macro_accuracy": macro_acc,
        "level_per_class": per_class,
        "frames_to_hit_mae": timing_mae,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("runs/move_dataset")])
    parser.add_argument("--arch", choices=("tcn", "mlp"), default="tcn")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("models/move_recognizer.pt"))
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--jitter", type=float, default=0.25, help="input noise in standard deviations (augmentation)")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    rows = load(args.data, arch=args.arch)
    if not rows["train"] or not rows["test"]:
        raise SystemExit(f"not enough data in {args.data} (need moves on both sides of the split)")
    train, test = tensors(rows["train"]), tensors(rows["test"])

    if args.arch == "tcn":
        mean = train[0].mean(dim=(0, 2))
        std = train[0].std(dim=(0, 2)) + 1e-4
        norm = lambda x: (x - mean[None, :, None]) / std[None, :, None]  # noqa: E731
        model: nn.Module = TemporalRecognizer(train[0].shape[1], args.dropout, args.hidden)
    else:
        mean = train[0].mean(0)
        std = train[0].std(0) + 1e-4
        norm = lambda x: (x - mean) / std  # noqa: E731
        model = Recognizer(train[0].shape[1], args.dropout, args.hidden)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    positive = float(train[1].mean())
    attack_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positive) / max(positive, 1e-3)))

    # Inverse-sqrt class weights for level classification so low/high/throw don't collapse into mid.
    level_mask_all = (train[1] > 0.5) & (train[2] >= 0)
    counts = torch.bincount(train[2][level_mask_all], minlength=len(LEVELS)).float().clamp_min(1.0)
    class_weights = (1.0 / torch.sqrt(counts))
    class_weights = class_weights / class_weights.mean()

    x, attack, level, timing = norm(train[0]), *train[1:]
    for _ in range(args.epochs):
        order = torch.randperm(len(x))
        model.train()
        for start in range(0, len(x), 256):
            batch = order[start:start + 256]
            xb = x[batch]
            if args.jitter > 0:
                xb = xb + args.jitter * torch.randn_like(xb)
            a, l, t = model(xb)
            loss = attack_loss(a, attack[batch])
            mask = (attack[batch] > 0.5) & (level[batch] >= 0)
            if mask.any():
                loss = loss + nn.functional.cross_entropy(
                    l[mask], level[batch][mask], weight=class_weights, label_smoothing=args.label_smoothing)
                loss = loss + 0.5 * nn.functional.smooth_l1_loss(t[mask], timing[batch][mask] / 30.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    report = {
        "arch": args.arch,
        "hidden": args.hidden,
        "train": evaluate(model, x, attack, level, timing),
        "test": evaluate(model, norm(test[0]), *test[1:]),
        "positive_share": positive,
        "window": WINDOW,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": args.arch,
        "hidden": args.hidden,
        "state": model.state_dict(),
        "mean": mean,
        "std": std,
        "inputs": int(train[0].shape[1]),
        "channels": int(train[0].shape[1]) if args.arch == "tcn" else SEQUENCE_CHANNELS,
        "window": WINDOW,
        "levels": LEVELS,
    }
    torch.save(payload, args.out)
    Path("runs/move_recognizer_report.json").parent.mkdir(parents=True, exist_ok=True)
    Path("runs/move_recognizer_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
