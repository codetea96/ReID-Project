from __future__ import annotations

import argparse
import math
import os
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    try:
        # torchvision>=0.13
        from torchvision.models import VGG16_Weights

        weights = VGG16_Weights.DEFAULT if pretrained else None
        model = models.vgg16(weights=weights)
    except Exception:
        # torchvision older compatibility
        model = models.vgg16(pretrained=pretrained)

    # Freeze backbone (features) and train classifier.
    for p in model.features.parameters():
        p.requires_grad = False

    # Keep VGG16 classifier structure but adjust the final output dim.
    if isinstance(model.classifier, nn.Sequential) and len(model.classifier) >= 7 and isinstance(model.classifier[6], nn.Linear):
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
    else:
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )
    return model


class ImageFolderWithPaths(datasets.ImageFolder):
    def __getitem__(self, index: int):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target, path


@torch.no_grad()
def evaluate(model: nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    loss_fn = nn.CrossEntropyLoss()

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = loss_fn(outputs, labels)
        preds = outputs.argmax(dim=1)

        batch_size = labels.size(0)
        total += batch_size
        total_loss += float(loss.item()) * batch_size
        total_correct += int((preds == labels).sum().item())

    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    return avg_loss, acc


@torch.no_grad()
def predict_labels(
    model: nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy().astype(int).tolist()

        y_pred.extend(preds)
        y_true.extend(labels.numpy().astype(int).tolist())

    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)


@torch.no_grad()
def predict_labels_with_paths(
    model: nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    paths: list[str] = []

    for batch in data_loader:
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            images, labels, batch_paths = batch
            paths.extend([str(p) for p in batch_paths])
        else:
            images, labels = batch
            paths.extend([""] * int(labels.size(0)))

        images = images.to(device, non_blocking=True)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy().astype(int).tolist()

        y_pred.extend(preds)
        y_true.extend(labels.numpy().astype(int).tolist())

    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64), paths


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def format_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> str:
    headers = ["true\\pred"] + class_names
    col_width = max(8, max(len(h) for h in headers))
    lines = []

    lines.append("Confusion matrix (rows=true, cols=pred):")
    lines.append(" ".join(h.rjust(col_width) for h in headers))
    for i, name in enumerate(class_names):
        row = [name] + [str(int(cm[i, j])) for j in range(len(class_names))]
        lines.append(" ".join(cell.rjust(col_width) for cell in row))
    return "\n".join(lines)


def format_classification_report(cm: np.ndarray, class_names: list[str]) -> str:
    num_classes = len(class_names)
    supports = cm.sum(axis=1).astype(np.int64)
    total = int(supports.sum())

    def safe_div(n: float, d: float) -> float:
        return n / d if d != 0 else 0.0

    rows: list[tuple[str, float, float, float, int]] = []
    for i in range(num_classes):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        rows.append((class_names[i], precision, recall, f1, int(supports[i])))

    macro_p = float(np.mean([r[1] for r in rows])) if rows else 0.0
    macro_r = float(np.mean([r[2] for r in rows])) if rows else 0.0
    macro_f1 = float(np.mean([r[3] for r in rows])) if rows else 0.0

    weights = supports / max(total, 1)
    weighted_p = float(np.sum([rows[i][1] * weights[i] for i in range(num_classes)])) if rows else 0.0
    weighted_r = float(np.sum([rows[i][2] * weights[i] for i in range(num_classes)])) if rows else 0.0
    weighted_f1 = float(np.sum([rows[i][3] * weights[i] for i in range(num_classes)])) if rows else 0.0

    acc = float(np.trace(cm) / max(total, 1))

    lines = []
    lines.append("Classification report:")
    lines.append(f"{'class':20s} {'precision':>9s} {'recall':>9s} {'f1':>9s} {'support':>9s}")
    for name, p, r, f1, sup in rows:
        lines.append(f"{name:20s} {p:9.3f} {r:9.3f} {f1:9.3f} {sup:9d}")
    lines.append(f"{'accuracy':20s} {'':9s} {'':9s} {acc:9.3f} {total:9d}")
    lines.append(f"{'macro avg':20s} {macro_p:9.3f} {macro_r:9.3f} {macro_f1:9.3f} {total:9d}")
    lines.append(f"{'weighted avg':20s} {weighted_p:9.3f} {weighted_r:9.3f} {weighted_f1:9.3f} {total:9d}")
    return "\n".join(lines)


def group_paths_by_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    paths: list[str],
    num_classes: int,
) -> list[list[list[str]]]:
    groups: list[list[list[str]]] = [[[] for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p, path in zip(y_true.tolist(), y_pred.tolist(), paths):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            groups[t][p].append(path)
    return groups


def build_mosaic_image(
    image_paths: list[str],
    *,
    max_images: int,
    thumb: int,
    pad: int,
    seed: int,
) -> np.ndarray:
    from PIL import Image

    paths = [p for p in image_paths if p]
    if not paths:
        canvas = Image.new("RGB", (thumb + pad * 2, thumb + pad * 2), (245, 245, 245))
        return np.asarray(canvas)

    rng = random.Random(seed)
    if len(paths) > max_images:
        paths = rng.sample(paths, max_images)

    k = len(paths)
    n_cols = int(math.ceil(math.sqrt(k)))
    n_rows = int(math.ceil(k / max(n_cols, 1)))
    width = n_cols * thumb + (n_cols + 1) * pad
    height = n_rows * thumb + (n_rows + 1) * pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))

    for idx, path in enumerate(paths):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (thumb, thumb), (200, 200, 200))
        img = img.resize((thumb, thumb), Image.BILINEAR)
        x = pad + (idx % n_cols) * (thumb + pad)
        y = pad + (idx // n_cols) * (thumb + pad)
        canvas.paste(img, (x, y))

    return np.asarray(canvas)


def save_confusion_matrix_examples_png(
    groups: list[list[list[str]]],
    class_names: list[str],
    out_path: Path,
    *,
    title: str,
    max_images_per_cell: int,
    thumb: int,
    pad: int,
    seed: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(class_names)
    if n == 0:
        return

    # Scale figure size with class count but keep it reasonable.
    cell_in = 3.2
    fig_w = min(24.0, max(6.4, n * cell_in))
    fig_h = min(24.0, max(6.4, n * cell_in))
    fig, axes = plt.subplots(nrows=n, ncols=n, figsize=(fig_w, fig_h), squeeze=False)

    for i in range(n):
        for j in range(n):
            ax = axes[i][j]
            ax.set_xticks([])
            ax.set_yticks([])

            mosaic = build_mosaic_image(
                groups[i][j],
                max_images=max_images_per_cell,
                thumb=thumb,
                pad=pad,
                seed=seed + i * 1000 + j,
            )
            ax.imshow(mosaic)

            count = len(groups[i][j])
            ax.text(
                0.02,
                0.98,
                str(count),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=11,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="none"),
            )

            # Visual hint: diagonal is correct (green), off-diagonal is error (red).
            spine_color = "#1a7f37" if i == j else "#b42318"
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(2.0)
                spine.set_edgecolor(spine_color)

            if i == 0:
                ax.set_title(f"pred: {class_names[j]}", fontsize=11, pad=10)
            if j == 0:
                ax.set_ylabel(f"true: {class_names[i]}", fontsize=11)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_confusion_matrix_png(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str,
    normalize: bool,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_display = cm.astype(np.float32)
    if normalize:
        row_sums = cm_display.sum(axis=1, keepdims=True)
        cm_display = np.divide(cm_display, np.maximum(row_sums, 1.0), out=np.zeros_like(cm_display), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_display, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = float(cm_display.max() / 2.0) if cm_display.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if normalize:
                text = f"{cm_display[i, j]:.2f}"
            else:
                text = str(int(cm[i, j]))
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if float(cm_display[i, j]) > thresh else "black",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def load_trained_model(model_path: Path, device: torch.device) -> nn.Module:
    # PyTorch>=2.6 defaults `weights_only=True`, which can't load full model objects.
    try:
        model = torch.load(str(model_path), map_location=device, weights_only=False)
    except TypeError:
        model = torch.load(str(model_path), map_location=device)
    model.eval()
    return model


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    parser = argparse.ArgumentParser(description="Train a closed-set face classification model (VGG16).")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (default: 0 for stability).")
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data" / "face")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Model path to evaluate in --eval-only mode (default: use --out-model).",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=repo_root / "models" / "face_classifier_vgg16.pt",
        help="Output model path (torch.save full model object).",
    )
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True, help="Use ImageNet-pretrained VGG16.")
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="Early stopping patience in epochs on valid_loss (0 disables; default: 5).",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum valid_loss decrease to qualify as improvement (default: 0.0).",
    )
    parser.add_argument(
        "--eval-test",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate on data_dir/test after training (default: true).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and only evaluate/plot confusion matrices using --model/--out-model.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="Directory to write confusion matrix PNGs (default: artifacts/face/metrics/<timestamp>).",
    )
    parser.add_argument(
        "--save-cm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save confusion matrix PNGs for valid/test (default: true).",
    )
    parser.add_argument(
        "--cm-max-images-per-cell",
        type=int,
        default=9,
        help="Max example images to show per confusion cell (default: 9).",
    )
    parser.add_argument(
        "--cm-thumb",
        type=int,
        default=56,
        help="Thumbnail size (pixels) for confusion example grids (default: 56).",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_root = args.data_dir / "train"
    valid_root = args.data_dir / "valid"
    if not train_root.exists():
        raise FileNotFoundError(f"Missing train dir: {train_root} (run face/split_face_dataset.py first)")
    if not valid_root.exists():
        raise FileNotFoundError(f"Missing valid dir: {valid_root} (run face/split_face_dataset.py first)")

    normalize = transforms.Normalize(mean=[0.5], std=[0.5])
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            normalize,
        ]
    )
    valid_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_dataset = datasets.ImageFolder(root=str(train_root), transform=train_transform)
    valid_dataset = datasets.ImageFolder(root=str(valid_root), transform=valid_transform)

    if len(train_dataset) == 0:
        raise RuntimeError(f"Empty train dataset: {train_root}")
    if len(valid_dataset) == 0:
        raise RuntimeError(f"Empty valid dataset: {valid_root}")

    class_names = list(train_dataset.classes)
    num_classes = len(class_names)
    print("Classes:", class_names)
    print("class_to_idx:", train_dataset.class_to_idx)
    print(f"Train: {len(train_dataset)} images, Valid: {len(valid_dataset)} images")

    num_workers = max(int(args.num_workers), 0)
    pin_memory = device.type == "cuda"
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )

    model_path_for_eval = args.model if args.model is not None else args.out_model
    if args.metrics_dir is None:
        run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
        metrics_dir = repo_root / "artifacts" / "face" / "metrics" / run_id
    else:
        metrics_dir = args.metrics_dir

    if args.eval_only:
        if not model_path_for_eval.exists():
            raise FileNotFoundError(f"Model not found for eval-only: {model_path_for_eval}")
        model = load_trained_model(model_path_for_eval, device).to(device)
        saved_names = getattr(model, "class_names", None)
        if saved_names:
            class_names = list(saved_names)
            num_classes = len(class_names)
            print("Using class_names from model:", class_names)
        else:
            print("Model has no class_names attribute, using dataset classes:", class_names)
    else:
        model = build_model(num_classes=num_classes, pretrained=args.pretrained).to(device)

    # Train only the parameters that require gradients.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable_params, lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    best_epoch = 0
    best_valid_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    if not args.eval_only:
        start = time.time()
        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            running_correct = 0
            seen = 0

            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                preds = outputs.argmax(dim=1)
                batch_size = labels.size(0)
                seen += batch_size
                running_loss += float(loss.item()) * batch_size
                running_correct += int((preds == labels).sum().item())

            train_loss = running_loss / max(seen, 1)
            train_acc = running_correct / max(seen, 1)
            valid_loss, valid_acc = evaluate(model, valid_loader, device)

            if valid_loss < (best_valid_loss - float(args.early_stop_min_delta)):
                best_valid_loss = valid_loss
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            print(
                f"Epoch {epoch:02d}/{args.epochs}: "
                f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% "
                f"valid_loss={valid_loss:.4f} valid_acc={valid_acc*100:.2f}%"
            )

            if int(args.early_stop_patience) > 0 and epochs_no_improve >= int(args.early_stop_patience):
                print(
                    f"Early stopping at epoch {epoch} "
                    f"(no valid_loss improvement for {epochs_no_improve} epoch(s), "
                    f"best_epoch={best_epoch}, best_valid_loss={best_valid_loss:.4f})."
                )
                break

        if best_state is None:
            raise RuntimeError("Training did not produce a best checkpoint.")

        model.load_state_dict(best_state)
        model.class_names = class_names
        args.out_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, str(args.out_model))

        elapsed = time.time() - start
        print(f"Saved best model (epoch={best_epoch}, valid_loss={best_valid_loss:.4f}) to: {args.out_model}")
        print(f"Elapsed: {elapsed:.1f}s")

    # Final evaluation (no augmentation)
    train_eval_dataset = datasets.ImageFolder(root=str(train_root), transform=valid_transform)
    train_eval_loader = torch.utils.data.DataLoader(
        train_eval_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    train_eval_loss, train_eval_acc = evaluate(model, train_eval_loader, device)
    valid_loss, valid_acc = evaluate(model, valid_loader, device)
    print(
        f"Final: "
        f"train_loss={train_eval_loss:.4f} train_acc={train_eval_acc*100:.2f}% "
        f"valid_loss={valid_loss:.4f} valid_acc={valid_acc*100:.2f}%"
    )

    # Valid confusion matrix
    valid_paths_dataset = ImageFolderWithPaths(root=str(valid_root), transform=valid_transform)
    valid_paths_loader = torch.utils.data.DataLoader(
        valid_paths_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    y_true_v, y_pred_v, valid_paths = predict_labels_with_paths(model, valid_paths_loader, device)
    cm_valid = confusion_matrix(y_true_v, y_pred_v, num_classes=num_classes)
    print(format_confusion_matrix(cm_valid, class_names))
    print(format_classification_report(cm_valid, class_names))
    if args.save_cm:
        valid_groups = group_paths_by_confusion(y_true_v, y_pred_v, valid_paths, num_classes=num_classes)
        save_confusion_matrix_examples_png(
            valid_groups,
            class_names,
            metrics_dir / "confusion_valid.png",
            title=f"Valid confusion examples (acc={valid_acc*100:.2f}%)",
            max_images_per_cell=int(args.cm_max_images_per_cell),
            thumb=int(args.cm_thumb),
            pad=2,
            seed=int(args.seed),
        )
        save_confusion_matrix_png(
            cm_valid,
            class_names,
            metrics_dir / "confusion_valid_counts.png",
            title=f"Valid confusion counts (acc={valid_acc*100:.2f}%)",
            normalize=False,
        )
        save_confusion_matrix_png(
            cm_valid,
            class_names,
            metrics_dir / "confusion_valid_norm.png",
            title=f"Valid confusion (normalized, acc={valid_acc*100:.2f}%)",
            normalize=True,
        )

    test_root = args.data_dir / "test"
    if args.eval_test and test_root.exists():
        test_dataset = datasets.ImageFolder(root=str(test_root), transform=valid_transform)
        if len(test_dataset) == 0:
            print(f"Test set is empty: {test_root}")
        else:
            test_loader = torch.utils.data.DataLoader(
                test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
            )
            test_loss, test_acc = evaluate(model, test_loader, device)
            test_paths_dataset = ImageFolderWithPaths(root=str(test_root), transform=valid_transform)
            test_paths_loader = torch.utils.data.DataLoader(
                test_paths_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
            y_true, y_pred, test_paths = predict_labels_with_paths(model, test_paths_loader, device)
            cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)

            print(f"Test: loss={test_loss:.4f} acc={test_acc*100:.2f}% (n={len(test_dataset)})")
            print(format_confusion_matrix(cm, class_names))
            print(format_classification_report(cm, class_names))
            if args.save_cm:
                test_groups = group_paths_by_confusion(y_true, y_pred, test_paths, num_classes=num_classes)
                save_confusion_matrix_examples_png(
                    test_groups,
                    class_names,
                    metrics_dir / "confusion_test.png",
                    title=f"Test confusion examples (acc={test_acc*100:.2f}%)",
                    max_images_per_cell=int(args.cm_max_images_per_cell),
                    thumb=int(args.cm_thumb),
                    pad=2,
                    seed=int(args.seed) + 9999,
                )
                save_confusion_matrix_png(
                    cm,
                    class_names,
                    metrics_dir / "confusion_test_counts.png",
                    title=f"Test confusion counts (acc={test_acc*100:.2f}%)",
                    normalize=False,
                )
                save_confusion_matrix_png(
                    cm,
                    class_names,
                    metrics_dir / "confusion_test_norm.png",
                    title=f"Test confusion (normalized, acc={test_acc*100:.2f}%)",
                    normalize=True,
                )
                print(f"Saved confusion matrix PNGs under: {metrics_dir}")
    elif args.eval_test:
        print(f"Test dir not found, skipping: {test_root}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
