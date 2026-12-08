import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Number of CIFAR-10 test samples (e.g. 1500 = 150/class). Set to None for all 10,000.
EVAL_SAMPLES: int | None = 1500
EVAL_BATCH_SIZE = 128

ARTIFACTS_DIR = Path("artifacts")
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"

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
    slug = model_name.lower().replace("-", "_").replace(" ", "_")
    return f"{slug}_cifar10.pt"


def replace_classifier_head(model: nn.Module, num_classes: int = 10) -> nn.Module:
    if isinstance(model, models.ResNet):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif isinstance(model, (models.EfficientNet, models.ConvNeXt)):
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: {type(model)}")
    return model


def load_finetuned_model(model_name: str, weights, builder, ckpt_path: Path) -> nn.Module:
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found for {model_name}: {ckpt_path}. Run finetune_models.py first."
        )

    model = builder(weights)
    model = replace_classifier_head(model, num_classes=10)
    payload = torch.load(ckpt_path, map_location=device)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def get_stratified_subset_indices(targets: list[int], num_samples: int | None, seed: int = 42) -> list[int]:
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


def use_amp(precision: str) -> bool:
    return precision == "fp16" and device.type == "cuda"


def evaluate_top1_accuracy(
    model: nn.Module,
    weights,
    subset_indices: list[int],
    precision: str = "fp32",
    batch_size: int = 128,
) -> float:
    model = model.to(device).eval()
    preprocess = weights.transforms()

    full_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=preprocess)
    dataset = Subset(full_dataset, subset_indices)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    correct = 0
    total = 0
    amp_enabled = use_amp(precision)

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    return (correct / total) * 100.0 if total > 0 else 0.0


def benchmark_model(
    model: nn.Module,
    batch_size: int = 1,
    precision: str = "fp32",
    warmup: int = 20,
    iters: int = 150,
) -> dict:
    model = model.to(device).eval()
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    amp_enabled = use_amp(precision)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.inference_mode():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _ = model(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    step_times_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(step_times_ms)
    mean_ms = float(arr.mean())
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    fps = (batch_size * 1000.0) / mean_ms
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "Params (M)": round(params_m, 2),
        "Latency Mean (ms)": round(mean_ms, 2),
        "Latency p95 (ms)": round(p95_ms, 2),
        "Throughput (FPS)": round(fps, 1),
        "Peak VRAM (MB)": round(peak_vram_mb, 1),
    }


def _annotate_bars(ax, fmt: str = "{:.1f}") -> None:
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3, fontsize=8)


def save_plots(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    saved: list[Path] = []
    df = df.copy()
    df["Config"] = df["Model"] + " (" + df["Precision"].str.upper() + ")"

    # 1. Latency (mean) comparison
    latency_path = out_dir / "latency_comparison.png"
    ax = df.pivot(index="Config", columns="Batch", values="Latency Mean (ms)").plot(
        kind="bar", figsize=(10, 5), title="Mean Latency per Batch"
    )
    ax.set_ylabel("Latency (ms / batch)")
    ax.set_xlabel("")
    ax.legend(title="Batch Size")
    plt.xticks(rotation=20, ha="right")
    _annotate_bars(ax, "{:.2f}")
    plt.tight_layout()
    plt.savefig(latency_path, dpi=150)
    plt.close()
    saved.append(latency_path)

    # 2. Top-1 Accuracy comparison (zoomed y-axis for readability)
    acc_df = df.drop_duplicates(["Model", "Precision"]).set_index("Config")["Top-1 Acc (%)"].dropna()
    if not acc_df.empty:
        acc_path = out_dir / "accuracy_comparison.png"
        ax = acc_df.plot(
            kind="bar", figsize=(10, 5), title="CIFAR-10 Test Top-1 Accuracy"
        )
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_xlabel("")
        low = max(0.0, float(acc_df.min()) - 5.0)
        ax.set_ylim(low, min(100.0, float(acc_df.max()) + 2.5))
        plt.xticks(rotation=20, ha="right")
        _annotate_bars(ax, "{:.2f}%")
        plt.tight_layout()
        plt.savefig(acc_path, dpi=150)
        plt.close()
        saved.append(acc_path)

    # 3. Throughput (FPS) comparison
    fps_path = out_dir / "fps_comparison.png"
    ax = df.pivot(index="Config", columns="Batch", values="Throughput (FPS)").plot(
        kind="bar", figsize=(10, 5), title="Throughput / FPS"
    )
    ax.set_ylabel("Images / second (FPS)")
    ax.set_xlabel("")
    ax.legend(title="Batch Size")
    plt.xticks(rotation=20, ha="right")
    _annotate_bars(ax, "{:.1f}")
    plt.tight_layout()
    plt.savefig(fps_path, dpi=150)
    plt.close()
    saved.append(fps_path)

    # 4. Peak VRAM comparison
    vram_path = out_dir / "peak_vram_comparison.png"
    ax = df.pivot(index="Config", columns="Batch", values="Peak VRAM (MB)").plot(
        kind="bar", figsize=(10, 5), title="Peak VRAM Usage"
    )
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_xlabel("")
    ax.legend(title="Batch Size")
    plt.xticks(rotation=20, ha="right")
    _annotate_bars(ax, "{:.0f}")
    plt.tight_layout()
    plt.savefig(vram_path, dpi=150)
    plt.close()
    saved.append(vram_path)

    return saved


def run_benchmark(
    precisions: list[str] | None = None,
    batches: list[int] | None = None,
    eval_samples: int | None = EVAL_SAMPLES,
) -> tuple[pd.DataFrame, list[Path]]:
    if precisions is None:
        precisions = ["fp32", "fp16"] if device.type == "cuda" else ["fp32"]
    if batches is None:
        batches = [1, 32]

    print(f"Running evaluation & benchmark on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base_test_dataset = datasets.CIFAR10(root="./data", train=False, download=True)
    subset_indices = get_stratified_subset_indices(base_test_dataset.targets, eval_samples)
    print(f"Evaluation sample count: {len(subset_indices)}")

    results: list[dict] = []

    for name, (weights, builder) in model_specs.items():
        ckpt_path = CHECKPOINTS_DIR / checkpoint_filename(name)
        print(f"\n=== Loading model: {name} ({ckpt_path}) ===")
        model = load_finetuned_model(name, weights, builder, ckpt_path)

        for precision in precisions:
            acc1 = evaluate_top1_accuracy(
                model, weights, subset_indices, precision=precision, batch_size=EVAL_BATCH_SIZE
            )
            print(f"  -> [{precision.upper()}] Top-1 Acc: {acc1:.2f}%")

            for batch_size in batches:
                print(f"  Benchmarking [{precision.upper()}] | batch={batch_size}...")
                metrics = benchmark_model(model, batch_size=batch_size, precision=precision)
                results.append({
                    "Model": name,
                    "Precision": precision,
                    "Batch": batch_size,
                    "Top-1 Acc (%)": round(acc1, 2),
                    **metrics,
                })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    print("\n=== BENCHMARK RESULTS ===")
    print(df.to_string(index=False))

    csv_path = RESULTS_DIR / "benchmark_results.csv"
    json_path = RESULTS_DIR / "benchmark_results.json"
    summary_txt_path = RESULTS_DIR / "benchmark_summary.txt"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary_txt_path.write_text(df.to_string(index=False) + "\n", encoding="utf-8")

    plot_paths = save_plots(df, RESULTS_DIR)
    return df, plot_paths


def launch_gradio_ui() -> None:
    import gradio as gr

    def _run_ui(prec_choice: str, batches_str: str, samples_val: int):
        precisions = ["fp32", "fp16"] if prec_choice == "FP32 + FP16" else [prec_choice.lower()]
        batches = [int(b.strip()) for b in batches_str.split(",") if b.strip().isdigit()]
        samples = None if samples_val <= 0 else int(samples_val)
        df, plots = run_benchmark(precisions=precisions, batches=batches or [1, 32], eval_samples=samples)
        return df, [str(p) for p in plots]

    with gr.Blocks(title="CNN GPU Benchmark Demo") as demo:
        gr.Markdown("## ResNet-50 vs EfficientNet-B0 vs ConvNeXt-Tiny – GPU Benchmark")
        with gr.Row():
            prec_dd = gr.Dropdown(
                choices=["FP32 + FP16", "FP32", "FP16"],
                value="FP32 + FP16" if device.type == "cuda" else "FP32",
                label="Precyzja",
            )
            batches_tb = gr.Textbox(value="1, 32", label="Batch sizes (po przecinku)")
            samples_num = gr.Number(value=EVAL_SAMPLES or 1500, label="Próbki testowe (0 = wszystkie 10k)")
        run_btn = gr.Button("Uruchom benchmark na żywo", variant="primary")
        out_df = gr.Dataframe(label="Wyniki")
        out_gallery = gr.Gallery(label="Wykresy porównawcze", columns=2)
        run_btn.click(_run_ui, inputs=[prec_dd, batches_tb, samples_num], outputs=[out_df, out_gallery])

    demo.launch(share=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CNN architectures on GPU.")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio web UI for live presentation.")
    args = parser.parse_args()

    if args.ui:
        launch_gradio_ui()
    else:
        run_benchmark()


if __name__ == "__main__":
    main()