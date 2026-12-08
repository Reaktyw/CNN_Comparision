import copy
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fine-tuning settings
EPOCHS = 3
FINETUNE_SAMPLES: int | None = 5000  # 500 per class; set to None for full 50,000 train set
FINETUNE_BATCH_SIZE = 64
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
VAL_SPLIT_RATIO = 0.1  # 10% of the training subset used for validation
FREEZE_BACKBONE_EPOCHS = 1  # train classifier head first (0 = train full model)

ARTIFACTS_DIR = Path("artifacts")
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"

model_specs = {
    "ResNet-50": (
        models.ResNet50_Weights.DEFAULT,
        lambda w: models.resnet50(weights=w),
    ),
    "EfficientNet-B0": (
        models.EfficientNet_B0_Weights.DEFAULT,
        lambda w: models.efficientnet_b0(weights=w),
    ),
    "ConvNeXt-Tiny": (
        models.ConvNeXt_Tiny_Weights.DEFAULT,
        lambda w: models.convnext_tiny(weights=w),
    ),
}


def checkpoint_filename(model_name: str) -> str:
    """Return a clean checkpoint filename for a given model name."""
    slug = model_name.lower().replace("-", "_").replace(" ", "_")
    return f"{slug}_cifar10.pt"


def replace_classifier_head(model: nn.Module, num_classes: int = 10) -> nn.Module:
    """Replace the final classification layer with a new head for num_classes."""
    if isinstance(model, models.ResNet):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif isinstance(model, models.EfficientNet):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif isinstance(model, models.ConvNeXt):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: {type(model)}")
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while keeping the classifier head trainable."""
    for param in model.parameters():
        param.requires_grad = trainable

    if isinstance(model, models.ResNet):
        for param in model.fc.parameters():
            param.requires_grad = True
    elif isinstance(model, (models.EfficientNet, models.ConvNeXt)):
        for param in model.classifier[-1].parameters():
            param.requires_grad = True


def get_optimizer_params(model: nn.Module, lr_backbone: float, lr_head: float) -> list[dict]:
    """Assign a lower learning rate to the backbone and a higher one to the new head."""
    if isinstance(model, models.ResNet):
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    elif isinstance(model, (models.EfficientNet, models.ConvNeXt)):
        head_params = list(model.classifier[-1].parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    else:
        raise ValueError(f"Unsupported model architecture: {type(model)}")

    return [
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]


def get_stratified_subset_indices(targets: list[int], num_samples: int | None, seed: int = 42) -> list[int]:
    """Return balanced per-class indices for faster training."""
    if num_samples is None or num_samples >= len(targets):
        return list(range(len(targets)))

    generator = torch.Generator().manual_seed(seed)
    num_classes = len(set(targets))
    per_class = max(1, num_samples // num_classes)

    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    selected: list[int] = []
    for label in sorted(by_class.keys()):
        class_indices = torch.tensor(by_class[label])
        perm = class_indices[torch.randperm(len(class_indices), generator=generator)].tolist()
        selected.extend(perm[:per_class])

    return selected


def get_stratified_split_indices(
    targets: list[int], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Split indices stratifying across classes into training and validation sets."""
    generator = torch.Generator().manual_seed(seed)
    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    train_indices: list[int] = []
    val_indices: list[int] = []

    for label in sorted(by_class.keys()):
        class_indices = torch.tensor(by_class[label])
        perm = class_indices[torch.randperm(len(class_indices), generator=generator)].tolist()
        val_count = max(1, int(len(perm) * val_ratio))
        val_indices.extend(perm[:val_count])
        train_indices.extend(perm[val_count:])

    return train_indices, val_indices


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> tuple[float, float]:
    """Return (average loss, Top-1 accuracy in %) for the given DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    avg_loss = total_loss / total if total > 0 else 0.0
    acc = (correct / total) * 100.0 if total > 0 else 0.0
    return avg_loss, acc


def finetune_model(
    model_name: str,
    model: nn.Module,
    weights,
    epochs: int = EPOCHS,
    max_samples: int | None = FINETUNE_SAMPLES,
    batch_size: int = FINETUNE_BATCH_SIZE,
    lr_backbone: float = LR_BACKBONE,
    lr_head: float = LR_HEAD,
    val_ratio: float = VAL_SPLIT_RATIO,
    freeze_backbone_epochs: int = FREEZE_BACKBONE_EPOCHS,
) -> tuple[nn.Module, list[dict]]:
    """Fine-tune the model on a CIFAR-10 subset and return (best_model, epoch_history)."""
    preprocess = weights.transforms()

    raw_train = datasets.CIFAR10(root="./data", train=True, download=True)
    subset_pool_indices = get_stratified_subset_indices(raw_train.targets, max_samples, seed=42)
    subset_targets = [raw_train.targets[i] for i in subset_pool_indices]

    rel_train_idx, rel_val_idx = get_stratified_split_indices(subset_targets, val_ratio=val_ratio, seed=42)
    train_idx = [subset_pool_indices[i] for i in rel_train_idx]
    val_idx = [subset_pool_indices[i] for i in rel_val_idx]

    train_dataset = Subset(
        datasets.CIFAR10(root="./data", train=True, download=False, transform=preprocess),
        train_idx,
    )
    val_dataset = Subset(
        datasets.CIFAR10(root="./data", train=True, download=False, transform=preprocess),
        val_idx,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = replace_classifier_head(model, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        get_optimizer_params(model, lr_backbone=lr_backbone, lr_head=lr_head),
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_acc = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        if freeze_backbone_epochs > 0:
            set_backbone_trainable(model, trainable=(epoch > freeze_backbone_epochs))

        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            train_correct += (outputs.argmax(dim=1) == targets).sum().item()
            train_total += targets.size(0)

        scheduler.step()

        train_loss = running_loss / train_total
        train_acc = (train_correct / train_total) * 100.0
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion)

        print(
            f"  Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%"
        )

        history.append({
            "Model": model_name,
            "Epoch": epoch,
            "Train Loss": round(train_loss, 4),
            "Train Acc (%)": round(train_acc, 2),
            "Val Loss": round(val_loss, 4),
            "Val Acc (%)": round(val_acc, 2),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"  -> Best val_acc: {best_val_acc:.2f}%")
    return model, history


def main() -> None:
    print(f"Running fine-tuning on device: {device}")
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    all_history: list[dict] = []

    for name, (weights, builder) in model_specs.items():
        print(f"\n=== Fine-tuning: {name} ===")
        model = builder(weights)
        model, history = finetune_model(name, model, weights)
        all_history.extend(history)

        ckpt_path = CHECKPOINTS_DIR / checkpoint_filename(name)
        torch.save(
            {
                "model_name": name,
                "num_classes": 10,
                "best_val_acc": max((row["Val Acc (%)"] for row in history), default=None),
                "state_dict": model.state_dict(),
            },
            ckpt_path,
        )
        print(f"  -> Saved checkpoint to: {ckpt_path}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    history_df = pd.DataFrame(all_history)
    csv_path = ARTIFACTS_DIR / "training_history.csv"
    json_path = ARTIFACTS_DIR / "training_history.json"
    history_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(all_history, indent=2), encoding="utf-8")

    print(f"\nSaved training history to:\n- {csv_path}\n- {json_path}")


if __name__ == "__main__":
    main()