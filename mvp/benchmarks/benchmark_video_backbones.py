"""Measure the exact EyeNet-GRU Tier 1 input shape on available backbones."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch

from gaze_pipeline.eve_video_training import build_eyenet_tier
from gaze_pipeline.eve_video_training import gaze_loss
from gaze_pipeline.video_backbones import ConvResidualAdapter2D, VideoTemporalAdapter


DEFAULT_BACKBONES = (
    "yolo26n", "yolo26s", "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    "convnext_tiny", "mobilenet_v3_large", "shufflenet_v2_x1_0",
)


def _adapter_parameter_count(model):
    return sum(
        parameter.numel()
        for module in model.modules()
        if isinstance(module, (ConvResidualAdapter2D, VideoTemporalAdapter))
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def _weight_hash(path):
    if path is None or not Path(path).is_file():
        return None
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def benchmark_one(backbone, weights_dir, device, repeats=3, warmup=1,
                  batch_size=2, time_steps=32, streams=4, side=128):
    row = {
        "architecture": "EyeNet-GRU Tier 1",
        "backbone": backbone,
        "input_shape_B_T_S_C_H_W": f"{batch_size}x{time_steps}x{streams}x3x{side}x{side}",
        "device": str(device),
        "status": "not_started",
        "failure": "",
    }
    free_before = None
    total_vram = None
    if device.type == "cuda":
        free_before, total_vram = torch.cuda.mem_get_info(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    try:
        model = build_eyenet_tier(1, backbone_dir=weights_dir, backbone_name=backbone).to(device)
        model.eval()
        model_info = getattr(model, "_backbone_metadata", {})
        row.update({
            "weight_file": model_info.get("weights_path"),
            "weight_sha256": model_info.get("weights_sha256") or _weight_hash(model_info.get("weights_path")),
            "feature_channels": json.dumps(model_info.get("feature_channels")),
            "feature_strides": json.dumps(model_info.get("feature_strides")),
            "parameters_total": sum(p.numel() for p in model.parameters()),
            "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "parameters_spatial_temporal_adapters": _adapter_parameter_count(model),
        })
        images = torch.zeros(batch_size, time_steps, streams, 3, side, side, device=device)
        head_angles = torch.zeros(batch_size, time_steps, streams, 2, device=device)
        latencies = []
        with torch.inference_mode():
            for index in range(warmup + repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_start = time.perf_counter()
                prediction = model(images, head_angles)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter() - step_start) * 1000
                if not torch.isfinite(prediction).all():
                    raise ValueError("benchmark forward produced non-finite gaze angles")
                if index >= warmup:
                    latencies.append(elapsed_ms)
        model.train()
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=1e-4,
        )
        targets = torch.zeros(batch_size, time_steps, streams, 2, device=device)
        valid = torch.ones(batch_size, time_steps, streams, dtype=torch.bool, device=device)
        train_latencies = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for index in range(warmup + repeats):
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_start = time.perf_counter()
            prediction = model(images, head_angles)
            loss = gaze_loss(prediction, targets, valid)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - step_start) * 1000
            if not torch.isfinite(loss):
                raise ValueError("benchmark training step produced a non-finite loss")
            if index >= warmup:
                train_latencies.append(elapsed_ms)
        row.update({
            "status": "ok",
            "prediction_shape": json.dumps(list(prediction.shape)),
            "forward_mean_ms": statistics.fmean(latencies),
            "forward_median_ms": statistics.median(latencies),
            "forward_p95_ms": sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))],
            "train_step_mean_ms": statistics.fmean(train_latencies),
            "train_step_median_ms": statistics.median(train_latencies),
            "train_step_p95_ms": sorted(train_latencies)[min(len(train_latencies) - 1, int(0.95 * len(train_latencies)))],
        })
    except torch.cuda.OutOfMemoryError as exc:
        row["status"] = "cuda_oom"
        row["failure"] = str(exc).splitlines()[0]
        if device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        row["status"] = "error"
        row["failure"] = f"{type(exc).__name__}: {exc}"
    finally:
        row["initially_free_vram_bytes"] = free_before
        row["total_vram_bytes"] = total_vram
        if device.type == "cuda":
            row["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated(device)
            row["peak_reserved_vram_bytes"] = torch.cuda.max_memory_reserved(device)
        else:
            row["peak_allocated_vram_bytes"] = None
            row["peak_reserved_vram_bytes"] = None
        row["benchmark_elapsed_seconds"] = time.perf_counter() - start
        if "model" in locals():
            del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return row


def run_benchmark(project_root, output_dir, backbones=DEFAULT_BACKBONES, device=None,
                  repeats=3, warmup=1):
    project_root = Path(project_root).resolve()
    mvp = project_root / "mvp"
    weights_dir = mvp / "models" / "weights" / "backbones"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(mvp / "models" / "torch_cache"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(mvp / "models" / "ultralytics_config"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rows = []
    output_csv = output_dir / "tier1_backbone_training_benchmark.csv"
    for backbone in backbones:
        row = benchmark_one(backbone, weights_dir, device, repeats=repeats, warmup=warmup)
        rows.append(row)
        fieldnames = sorted({key for item in rows for key in item})
        with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        print(f"{backbone}: {row['status']}; {row.get('forward_median_ms')} ms; {row.get('peak_allocated_vram_bytes')} VRAM bytes", flush=True)
    return output_csv, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backbones", nargs="+", default=list(DEFAULT_BACKBONES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    run_benchmark(args.project_root, args.output_dir, args.backbones, args.device, args.repeats, args.warmup)


if __name__ == "__main__":
    main()
