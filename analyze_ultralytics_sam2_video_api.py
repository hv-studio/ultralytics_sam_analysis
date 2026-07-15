#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def configure_import_paths() -> None:
    root = ROOT.resolve()
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != root]
    sys.path.insert(0, str(root / "ultralytics"))
    sys.path.insert(0, str(root / "sam2"))


configure_import_paths()

from sam2.build_sam import build_sam2_video_predictor  # noqa: E402
from ultralytics import SAM  # noqa: E402
from ultralytics.utils import YAML  # noqa: E402


VIDEO_PATH = ROOT / "examples" / "demo_vehicle.mp4"
FRAME_DIR = ROOT / "examples" / "demo_vehicle_frames"
OFFICIAL_WEIGHT = ROOT / "weights" / "sam2.1_hiera_tiny.pt"
ULTRA_ALIAS_WEIGHT = ROOT / "weights" / "sam2.1_t.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
PROMPT_BOX = np.array([870.0, 285.0, 1275.0, 719.0], dtype=np.float32)
OFFICIAL_RESULTS_JSON = ROOT / "benchmark_sam2_results.json"
OUTPUT_PATH = ROOT / "ultralytics_sam2_video_routing_analysis.json"


def ensure_weight_alias(src: Path, alias_name: str) -> Path:
    alias = src.parent / alias_name
    if alias.exists():
        return alias
    alias.symlink_to(src.name)
    return alias


ensure_weight_alias(OFFICIAL_WEIGHT, ULTRA_ALIAS_WEIGHT.name)


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cudagraph_step_begin() -> None:
    mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
    if callable(mark_step):
        mark_step()


def collect_env() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": props.name,
        "gpu_total_memory_gb": round(props.total_memory / (1024**3), 2),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "fps",
        "e2e_ms_per_frame",
        "preprocess_ms_per_frame",
        "inference_ms_per_frame",
        "postprocess_ms_per_frame",
        "tracker_overhead_ms_per_frame",
        "peak_vram_mb",
    ]
    out: dict[str, float] = {}
    for key in keys:
        values = [run[key] for run in runs]
        out[key] = statistics.mean(values)
        out[f"{key}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
    return out


def route_probe_predict() -> dict[str, Any]:
    model = SAM(str(ULTRA_ALIAS_WEIGHT))
    frame_counts: list[int] = []
    try:
        for frame_idx, result in enumerate(
            model.predict(
                source=str(VIDEO_PATH),
                stream=True,
                bboxes=PROMPT_BOX.tolist(),
                half=True,
                verbose=False,
                save=False,
            )
        ):
            frame_counts.append(0 if result.boxes is None else len(result.boxes))
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "predictor_class": "SAM2Predictor",
        "frame_detection_counts_first_11_frames": frame_counts,
        "interpretation": "Frame 0 uses the box prompt; later frames fall back to segment-all because prompts are popped once.",
    }


def route_probe_track() -> dict[str, Any]:
    tracker_cfg = YAML.load(ROOT / "ultralytics" / "ultralytics" / "cfg" / "trackers" / "botsort.yaml")
    model = SAM(str(ULTRA_ALIAS_WEIGHT))
    frame_counts: list[int] = []
    frame_track_ids: list[list[int] | None] = []
    try:
        for frame_idx, result in enumerate(
            model.track(
                source=str(VIDEO_PATH),
                stream=True,
                bboxes=PROMPT_BOX.tolist(),
                half=True,
                verbose=False,
                save=False,
            )
        ):
            count = 0 if result.boxes is None else len(result.boxes)
            ids = None
            if result.boxes is not None and result.boxes.is_track:
                ids = result.boxes.id.int().tolist()
            frame_counts.append(count)
            frame_track_ids.append(ids)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "predictor_class": "SAM2Predictor",
        "tracker_backend": tracker_cfg["tracker_type"],
        "with_reid": tracker_cfg["with_reid"],
        "frame_detection_counts_first_11_frames": frame_counts,
        "frame_track_ids_first_11_frames": frame_track_ids,
        "interpretation": "High-level track() is SAM2Predictor plus BoT-SORT; it is not routed to SAM2VideoPredictor.",
    }


def benchmark_track_config(half: bool, runs: int = 3) -> dict[str, Any]:
    model = SAM(str(ULTRA_ALIAS_WEIGHT))

    # Full-video warmup because the demo clip only has 11 frames, which already exceeds the 5-frame minimum.
    for _ in model.track(
        source=str(VIDEO_PATH),
        stream=True,
        bboxes=PROMPT_BOX.tolist(),
        half=half,
        verbose=False,
        save=False,
    ):
        pass

    run_summaries: list[dict[str, float]] = []
    exemplar_track_ids: list[list[int] | None] | None = None
    for _ in range(runs):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cuda_sync()
        t0 = time.perf_counter()
        frame_count = 0
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0
        frame_track_ids: list[list[int] | None] = []
        for result in model.track(
            source=str(VIDEO_PATH),
            stream=True,
            bboxes=PROMPT_BOX.tolist(),
            half=half,
            verbose=False,
            save=False,
        ):
            frame_count += 1
            preprocess_ms += result.speed["preprocess"]
            inference_ms += result.speed["inference"]
            postprocess_ms += result.speed["postprocess"]
            ids = None
            if result.boxes is not None and result.boxes.is_track:
                ids = result.boxes.id.int().tolist()
            frame_track_ids.append(ids)
        cuda_sync()
        t1 = time.perf_counter()
        e2e_ms = (t1 - t0) * 1000.0
        tracker_overhead_ms = e2e_ms - preprocess_ms - inference_ms - postprocess_ms
        run_summaries.append(
            {
                "fps": frame_count / (t1 - t0),
                "e2e_ms_per_frame": e2e_ms / frame_count,
                "preprocess_ms_per_frame": preprocess_ms / frame_count,
                "inference_ms_per_frame": inference_ms / frame_count,
                "postprocess_ms_per_frame": postprocess_ms / frame_count,
                "tracker_overhead_ms_per_frame": tracker_overhead_ms / frame_count,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024**2),
            }
        )
        if exemplar_track_ids is None:
            exemplar_track_ids = frame_track_ids

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "half": half,
        "runs": runs,
        "aggregate": summarize_runs(run_summaries),
        "run_metrics": run_summaries,
        "example_track_ids_first_11_frames": exemplar_track_ids,
    }


def official_reference_masks() -> dict[int, torch.Tensor]:
    predictor = build_sam2_video_predictor(
        SAM2_CFG,
        str(OFFICIAL_WEIGHT),
        device="cuda",
        vos_optimized=False,
    )
    masks_by_frame: dict[int, torch.Tensor] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(video_path=str(FRAME_DIR))
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            box=PROMPT_BOX,
        )
        for frame_idx, obj_ids, masks in predictor.propagate_in_video(
            inference_state=state,
            start_frame_idx=0,
            max_frame_num_to_track=11,
            reverse=False,
        ):
            masks_by_frame[int(frame_idx)] = (masks[0] > 0).to(torch.bool).cpu()
    del predictor
    gc.collect()
    torch.cuda.empty_cache()
    return masks_by_frame


def mask_iou(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    inter = torch.logical_and(mask_a, mask_b).sum().item()
    union = torch.logical_or(mask_a, mask_b).sum().item()
    return inter / union if union else 1.0


def semantic_validation() -> dict[str, Any]:
    reference_masks = official_reference_masks()
    model = SAM(str(ULTRA_ALIAS_WEIGHT))
    first_track_id: int | None = None
    best_match: dict[int, dict[str, float | int | None]] = {}
    persistent_track_iou: dict[int, float | None] = {}
    for frame_idx, result in enumerate(
        model.track(
            source=str(VIDEO_PATH),
            stream=True,
            bboxes=PROMPT_BOX.tolist(),
            half=True,
            verbose=False,
            save=False,
        )
    ):
        ids = None
        if result.boxes is not None and result.boxes.is_track:
            ids = result.boxes.id.int().tolist()
        if frame_idx == 0 and ids:
            first_track_id = ids[0]

        best_iou = None
        best_track_id = None
        persistent_iou = None
        if ids and result.masks is not None:
            for idx, track_id in enumerate(ids):
                current_mask = result.masks.data[idx].to(torch.bool).cpu()
                current_iou = mask_iou(current_mask, reference_masks[frame_idx])
                if best_iou is None or current_iou > best_iou:
                    best_iou = current_iou
                    best_track_id = track_id
                if track_id == first_track_id:
                    persistent_iou = current_iou

        best_match[frame_idx] = {"track_id": best_track_id, "iou": best_iou}
        persistent_track_iou[frame_idx] = persistent_iou

    del model
    gc.collect()
    torch.cuda.empty_cache()

    valid = [value for value in persistent_track_iou.values() if value is not None]
    return {
        "reference": "official_sam2_bf16_tracker",
        "first_track_id": first_track_id,
        "best_match_per_frame": best_match,
        "persistent_track_iou_per_frame": persistent_track_iou,
        "persistent_track_mean_iou": statistics.mean(valid) if valid else None,
        "persistent_track_min_iou": min(valid) if valid else None,
    }


def official_speed_reference() -> dict[str, Any]:
    if not OFFICIAL_RESULTS_JSON.exists():
        return {"status": "missing", "path": str(OFFICIAL_RESULTS_JSON)}
    data = json.loads(OFFICIAL_RESULTS_JSON.read_text())
    official = data["suites"]["sam2"]["cases"]["official_vos_bf16"]["aggregate"]
    return {"status": "ok", "aggregate": official}


def loading_probe() -> dict[str, Any]:
    out: dict[str, Any] = {
        "requested_weight": str(OFFICIAL_WEIGHT.relative_to(ROOT)),
        "supported_alias_weight": str(ULTRA_ALIAS_WEIGHT.relative_to(ROOT)),
    }
    try:
        SAM(str(OFFICIAL_WEIGHT.relative_to(ROOT)))
        out["official_name_load"] = {"status": "ok"}
    except Exception as exc:  # noqa: BLE001
        out["official_name_load"] = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    model = SAM(str(ULTRA_ALIAS_WEIGHT.relative_to(ROOT)))
    out["alias_load"] = {
        "status": "ok",
        "predictor_class": model.task_map["segment"]["predictor"].__name__,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this analysis.")

    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output: dict[str, Any] = {
        "environment": collect_env(),
        "loading_probe": loading_probe(),
        "routing_probe": {
            "predict_with_box": route_probe_predict(),
            "track_with_box": route_probe_track(),
        },
        "highlevel_track_benchmarks": {
            "fp32_default": benchmark_track_config(half=False, runs=3),
            "fp16": benchmark_track_config(half=True, runs=3),
        },
        "official_speed_reference": official_speed_reference(),
        "semantic_validation": semantic_validation(),
    }

    official_ref = output["official_speed_reference"]
    highlevel_fp16 = output["highlevel_track_benchmarks"]["fp16"]["aggregate"]
    if official_ref["status"] == "ok":
        official_vos = official_ref["aggregate"]
        output["comparison"] = {
            "official_vos_bf16_fps": official_vos["fps"],
            "official_vos_bf16_e2e_ms_per_frame": official_vos["e2e_ms_per_frame"],
            "highlevel_track_fp16_fps": highlevel_fp16["fps"],
            "highlevel_track_fp16_e2e_ms_per_frame": highlevel_fp16["e2e_ms_per_frame"],
            "official_is_faster_by_x_fps": official_vos["fps"] / highlevel_fp16["fps"],
            "highlevel_is_slower_by_x_latency": highlevel_fp16["e2e_ms_per_frame"] / official_vos["e2e_ms_per_frame"],
        }

    OUTPUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"\nSaved analysis to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
