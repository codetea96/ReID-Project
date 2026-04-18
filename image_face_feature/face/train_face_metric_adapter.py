from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from arcface_onnx import ArcFaceONNX


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _iter_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]


def _load_face_bgr(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim != 3 or img.shape[2] != 3:
        return None
    if img.shape[0] != 112 or img.shape[1] != 112:
        img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
    return img


def _precompute_embeddings(arc: ArcFaceONNX, image_paths: list[Path]) -> tuple[torch.Tensor, list[str]]:
    embs: list[np.ndarray] = []
    kept_paths: list[str] = []
    for p in image_paths:
        bgr = _load_face_bgr(p)
        if bgr is None:
            continue
        try:
            emb = arc.embed(bgr)
        except Exception:
            continue
        embs.append(emb.astype(np.float32, copy=False))
        kept_paths.append(str(p))

    if not embs:
        return torch.empty((0, 512), dtype=torch.float32), []
    arr = np.stack(embs, axis=0).astype(np.float32, copy=False)
    # ArcFaceONNX.embed already returns L2-normalized, but keep it safe.
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    return torch.from_numpy(arr), kept_paths


class MetricAdapter(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = F.normalize(x, dim=1)
        return x


def cosine_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    margin: float,
) -> torch.Tensor:
    # Expect normalized embeddings.
    sim_ap = torch.sum(anchor * positive, dim=1)
    sim_an = torch.sum(anchor * negative, dim=1)
    return torch.relu(sim_an - sim_ap + float(margin)).mean()


@torch.no_grad()
def build_centroids(
    adapter: nn.Module,
    known_train_embs: dict[str, torch.Tensor],
    class_names: list[str],
    device: torch.device,
) -> torch.Tensor:
    adapter.eval()
    centroids: list[torch.Tensor] = []
    for name in class_names:
        x = known_train_embs[name].to(device)
        z = adapter(x)
        c = z.mean(dim=0)
        c = F.normalize(c, dim=0)
        centroids.append(c)
    return torch.stack(centroids, dim=0)  # (K, D)


@dataclass
class EvalMetrics:
    known_acc: float
    known_mean_true_sim: float
    unknown_min: float
    unknown_mean: float
    unknown_max: float
    threshold: float
    unknown_far_at_threshold: float | None
    separation: float


@torch.no_grad()
def evaluate_split(
    adapter: nn.Module,
    centroids: torch.Tensor,
    *,
    known_embs: torch.Tensor,
    known_labels: torch.Tensor,
    unknown_embs: torch.Tensor,
    target_far: float,
    device: torch.device,
) -> EvalMetrics:
    adapter.eval()
    centroids = centroids.to(device)

    # Known accuracy and true-centroid similarity.
    if known_embs.numel() == 0:
        known_acc = 0.0
        known_mean_true_sim = 0.0
    else:
        z = adapter(known_embs.to(device))
        sims = z @ centroids.t()
        pred = torch.argmax(sims, dim=1).cpu()
        known_labels_cpu = known_labels.cpu()
        known_acc = float((pred == known_labels_cpu).float().mean().item())
        idx = torch.arange(sims.size(0), device=sims.device)
        true_sim = sims[idx, known_labels_cpu.to(sims.device)]
        known_mean_true_sim = float(true_sim.mean().item())

    # Unknown stats and threshold calibration.
    if unknown_embs.numel() == 0:
        raise RuntimeError("Unknown split is empty; cannot calibrate threshold.")
    z_u = adapter(unknown_embs.to(device))
    sims_u = z_u @ centroids.t()
    max_sims = torch.max(sims_u, dim=1).values.detach().cpu().numpy().astype(np.float32)
    u_min = float(np.min(max_sims))
    u_mean = float(np.mean(max_sims))
    u_max = float(np.max(max_sims))

    q = 1.0 - float(target_far)
    q = min(max(q, 0.0), 1.0)
    threshold = float(np.quantile(max_sims, q))

    far = None
    if float(target_far) >= 0.0:
        far = float(np.mean(max_sims >= threshold))

    separation = float(known_mean_true_sim - u_mean)
    return EvalMetrics(
        known_acc=known_acc,
        known_mean_true_sim=known_mean_true_sim,
        unknown_min=u_min,
        unknown_mean=u_mean,
        unknown_max=u_max,
        threshold=threshold,
        unknown_far_at_threshold=far,
        separation=separation,
    )


def _format_metrics(prefix: str, m: EvalMetrics) -> str:
    parts = [
        f"{prefix}known_acc={m.known_acc*100:.2f}%",
        f"{prefix}known_mean_true_sim={m.known_mean_true_sim:.4f}",
        f"{prefix}unknown_max_cosine(min/mean/max)={m.unknown_min:.4f}/{m.unknown_mean:.4f}/{m.unknown_max:.4f}",
        f"{prefix}threshold={m.threshold:.4f}",
        f"{prefix}separation={m.separation:.4f}",
    ]
    return " ".join(parts)


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Metric learning with Unknown negatives (ArcFace fixed + trainable adapter).")
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data" / "face")
    parser.add_argument("--unknown-class", type=str, default="Unknown")
    parser.add_argument("--exclude-class", type=str, action="append", default=[], help="Extra class names to exclude from known classes.")

    parser.add_argument("--arcface-model-root", type=Path, default=repo_root / "models" / "arcface")
    parser.add_argument("--prefer-gpu", action=argparse.BooleanOptionalAction, default=False, help="Use CUDAExecutionProvider if available.")

    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--p-unknown", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0, help="Reserved (embeddings are precomputed in-process).")

    parser.add_argument("--out-model", type=Path, default=repo_root / "models" / "face_metric_adapter.pt")
    parser.add_argument("--out-gallery", type=Path, default=repo_root / "models" / "face_gallery_metric_adapter.npz")
    parser.add_argument("--target-far", type=float, default=0.01)
    parser.add_argument("--run-dir", type=Path, default=None, help="Default: artifacts/face/metric_adapter/<timestamp>/")
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=0,
        help="Number of optimization steps per epoch (0 = auto based on dataset size; recommended for small datasets).",
    )
    args = parser.parse_args()

    set_seed(int(args.seed))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_root = args.data_dir / "train"
    valid_root = args.data_dir / "valid"
    test_root = args.data_dir / "test"
    if not train_root.exists():
        raise FileNotFoundError(f"Missing train dir: {train_root} (run face/split_face_dataset.py first)")

    unknown_name = str(args.unknown_class)
    exclude = {unknown_name, *[c for c in (args.exclude_class or []) if c]}
    known_class_dirs = [d for d in sorted(train_root.iterdir()) if d.is_dir() and d.name not in exclude]
    class_names = [d.name for d in known_class_dirs]
    if not class_names:
        raise RuntimeError(f"No known classes under {train_root} after excluding: {sorted(exclude)}")

    unknown_train_dir = train_root / unknown_name
    if not unknown_train_dir.exists():
        raise FileNotFoundError(f"Missing Unknown train dir: {unknown_train_dir}")

    if len(class_names) < 2 and float(args.p_unknown) < 1.0:
        print("Warning: only one known class; forcing p_unknown=1.0 (no other-known negatives available).")
        args.p_unknown = 1.0

    # Output dirs
    if args.run_dir is None:
        run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = repo_root / "artifacts" / "face" / "metric_adapter" / run_id
    else:
        run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    # ArcFace embeddings (fixed)
    arc = ArcFaceONNX(args.arcface_model_root, prefer_gpu=bool(args.prefer_gpu))

    print("Precomputing train embeddings...")
    known_train_embs: dict[str, torch.Tensor] = {}
    known_train_paths: dict[str, list[str]] = {}
    known_total = 0
    for cls in class_names:
        paths = _iter_images(train_root / cls)
        if len(paths) < 2:
            raise RuntimeError(f"Need >=2 images for class '{cls}' in train; got {len(paths)} under {train_root/cls}")
        embs, kept = _precompute_embeddings(arc, paths)
        if embs.size(0) < 2:
            raise RuntimeError(f"Failed to extract embeddings for class '{cls}' (kept={embs.size(0)})")
        known_train_embs[cls] = embs
        known_train_paths[cls] = kept
        known_total += int(embs.size(0))
        print(f"  {cls}: {embs.size(0)}")

    unknown_train_paths = _iter_images(unknown_train_dir)
    if not unknown_train_paths:
        raise RuntimeError(f"Empty Unknown train set: {unknown_train_dir}")
    unknown_train_embs, unknown_train_kept = _precompute_embeddings(arc, unknown_train_paths)
    if unknown_train_embs.size(0) == 0:
        raise RuntimeError(f"Failed to extract embeddings for Unknown train set under: {unknown_train_dir}")
    print(f"  {unknown_name}: {unknown_train_embs.size(0)}")

    def precompute_known_split(split_root: Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        embs_all: list[torch.Tensor] = []
        labels_all: list[int] = []
        paths_all: list[str] = []
        for i, cls in enumerate(class_names):
            paths = _iter_images(split_root / cls)
            if not paths:
                continue
            embs, kept = _precompute_embeddings(arc, paths)
            if embs.size(0) == 0:
                continue
            embs_all.append(embs)
            labels_all.extend([i] * int(embs.size(0)))
            paths_all.extend(kept)
        if not embs_all:
            return torch.empty((0, 512), dtype=torch.float32), torch.empty((0,), dtype=torch.int64), []
        E = torch.cat(embs_all, dim=0)
        y = torch.tensor(labels_all, dtype=torch.int64)
        return E, y, paths_all

    def precompute_unknown_split(split_root: Path) -> tuple[torch.Tensor, list[str]]:
        paths = _iter_images(split_root / unknown_name)
        if not paths:
            return torch.empty((0, 512), dtype=torch.float32), []
        E, kept = _precompute_embeddings(arc, paths)
        return E, kept

    print("Precomputing valid/test embeddings...")
    valid_known_embs, valid_known_labels, valid_known_paths = precompute_known_split(valid_root)
    valid_unknown_embs, valid_unknown_paths = precompute_unknown_split(valid_root)
    test_known_embs, test_known_labels, test_known_paths = precompute_known_split(test_root)
    test_unknown_embs, test_unknown_paths = precompute_unknown_split(test_root)
    if valid_unknown_embs.size(0) == 0 and float(args.target_far) > 0.0:
        raise RuntimeError(f"valid/{unknown_name} is empty; cannot calibrate threshold. Path: {valid_root/unknown_name}")

    # Adapter model
    adapter = MetricAdapter(out_dim=int(args.embedding_dim)).to(device)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(args.lr))

    # Steps per epoch: auto-scale for small datasets.
    if int(args.steps_per_epoch) > 0:
        steps_per_epoch = int(args.steps_per_epoch)
    else:
        steps_per_epoch = max(50, int(np.ceil(known_total / max(int(args.batch_size), 1))) * 100)
    print(f"steps_per_epoch={steps_per_epoch} (known_total={known_total}, batch_size={int(args.batch_size)})")

    # Training bookkeeping
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_valid: EvalMetrics | None = None
    history: list[dict] = []

    # Helper pools for sampling
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    known_names = list(class_names)
    other_known_names = {c: [x for x in known_names if x != c] for c in known_names}
    p_unknown = float(args.p_unknown)
    batch_size = int(args.batch_size)

    rng = random.Random(int(args.seed))

    print("Training...")
    for epoch in range(1, int(args.epochs) + 1):
        adapter.train()
        running_loss = 0.0

        for _step in range(steps_per_epoch):
            # Sample a batch of triplets in ArcFace space (CPU), then move to device.
            a_list: list[torch.Tensor] = []
            p_list: list[torch.Tensor] = []
            n_list: list[torch.Tensor] = []

            for _ in range(batch_size):
                cls = rng.choice(known_names)
                embs = known_train_embs[cls]
                n = int(embs.size(0))
                i1 = rng.randrange(n)
                i2 = rng.randrange(n - 1)
                if i2 >= i1:
                    i2 += 1
                a_list.append(embs[i1])
                p_list.append(embs[i2])

                use_unknown = rng.random() < p_unknown or len(other_known_names.get(cls, [])) == 0
                if use_unknown:
                    j = rng.randrange(int(unknown_train_embs.size(0)))
                    n_list.append(unknown_train_embs[j])
                else:
                    neg_cls = rng.choice(other_known_names[cls])
                    neg_embs = known_train_embs[neg_cls]
                    j = rng.randrange(int(neg_embs.size(0)))
                    n_list.append(neg_embs[j])

            anchor = torch.stack(a_list, dim=0).to(device)
            positive = torch.stack(p_list, dim=0).to(device)
            negative = torch.stack(n_list, dim=0).to(device)

            optimizer.zero_grad(set_to_none=True)
            za = adapter(anchor)
            zp = adapter(positive)
            zn = adapter(negative)
            loss = cosine_triplet_loss(za, zp, zn, margin=float(args.margin))
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())

        # End of epoch eval
        centroids = build_centroids(adapter, known_train_embs, class_names, device)
        valid_metrics = evaluate_split(
            adapter,
            centroids,
            known_embs=valid_known_embs,
            known_labels=valid_known_labels,
            unknown_embs=valid_unknown_embs,
            target_far=float(args.target_far),
            device=device,
        )

        avg_loss = running_loss / max(steps_per_epoch, 1)
        print(
            f"Epoch {epoch:02d}/{int(args.epochs)}: "
            f"loss={avg_loss:.4f} "
            + _format_metrics("valid_", valid_metrics)
        )

        history.append(
            {
                "epoch": epoch,
                "loss": avg_loss,
                **{f"valid_{k}": v for k, v in asdict(valid_metrics).items()},
            }
        )

        better = False
        if best_valid is None:
            better = True
        else:
            if valid_metrics.separation > best_valid.separation + 1e-9:
                better = True
            elif abs(valid_metrics.separation - best_valid.separation) <= 1e-9:
                if valid_metrics.known_acc > best_valid.known_acc + 1e-9:
                    better = True

        if better:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            best_valid = valid_metrics

    if best_state is None or best_valid is None:
        raise RuntimeError("Training did not produce a best checkpoint.")

    # Load best and compute final gallery/threshold from valid (best epoch)
    adapter.load_state_dict(best_state)
    adapter.eval()
    centroids = build_centroids(adapter, known_train_embs, class_names, device)
    # Re-evaluate to get threshold on valid (deterministic).
    best_valid = evaluate_split(
        adapter,
        centroids,
        known_embs=valid_known_embs,
        known_labels=valid_known_labels,
        unknown_embs=valid_unknown_embs,
        target_far=float(args.target_far),
        device=device,
    )

    # Test evaluation at valid-calibrated threshold.
    test_metrics = evaluate_split(
        adapter,
        centroids,
        known_embs=test_known_embs,
        known_labels=test_known_labels,
        unknown_embs=test_unknown_embs if test_unknown_embs.numel() else valid_unknown_embs,
        target_far=float(args.target_far),
        device=device,
    )
    # FAR on test unknown at the calibrated threshold.
    far_test = None
    if test_unknown_embs.numel():
        with torch.no_grad():
            z_u = adapter(test_unknown_embs.to(device))
            sims_u = z_u @ centroids.to(device).t()
            max_sims = torch.max(sims_u, dim=1).values.detach().cpu().numpy().astype(np.float32)
            far_test = float(np.mean(max_sims >= float(best_valid.threshold)))

    # Save model dict
    model_payload = {
        "state_dict": best_state,
        "embedding_dim": int(args.embedding_dim),
        "class_names": class_names,
        "unknown_class": unknown_name,
        "arcface_model_root": str(args.arcface_model_root),
        "train_hparams": {
            "epochs": int(args.epochs),
            "steps_per_epoch": int(steps_per_epoch),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "margin": float(args.margin),
            "p_unknown": float(args.p_unknown),
            "seed": int(args.seed),
            "target_far": float(args.target_far),
        },
        "best_epoch": int(best_epoch),
        "valid_threshold": float(best_valid.threshold),
        "valid_metrics": asdict(best_valid),
        "test_far_at_valid_threshold": far_test,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model_payload, str(args.out_model))

    # Save gallery (centroids + threshold)
    centroids_np = centroids.detach().cpu().numpy().astype(np.float32)
    centroids_np = centroids_np / (np.linalg.norm(centroids_np, axis=1, keepdims=True) + 1e-12)
    args.out_gallery.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(args.out_gallery),
        class_names=np.asarray(class_names),
        centroids=centroids_np,
        threshold=np.asarray(float(best_valid.threshold), dtype=np.float32),
    )

    # Save run artifacts
    (run_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary_lines = []
    summary_lines.append("Face metric adapter training summary")
    summary_lines.append(f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append(f"device: {device}")
    summary_lines.append(f"class_names: {class_names}")
    summary_lines.append(f"unknown_class: {unknown_name}")
    summary_lines.append("")
    summary_lines.append("Best (valid):")
    summary_lines.append(f"  epoch: {best_epoch}")
    summary_lines.append(f"  " + _format_metrics("", best_valid))
    summary_lines.append("")
    summary_lines.append("Test (centroid classification):")
    summary_lines.append(
        f"  known_acc={test_metrics.known_acc*100:.2f}% "
        f"known_mean_true_sim={test_metrics.known_mean_true_sim:.4f}"
    )
    if far_test is not None:
        summary_lines.append(f"  unknown_far@valid_threshold={far_test:.4f} (threshold={float(best_valid.threshold):.4f})")
    else:
        summary_lines.append("  unknown_far@valid_threshold=N/A (no test/Unknown)")
    summary_path = run_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"Saved model: {args.out_model}")
    print(f"Saved gallery: {args.out_gallery}")
    print(f"Saved run dir: {run_dir}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

