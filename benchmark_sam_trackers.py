#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parent


def configure_import_paths() -> None:
    root = ROOT.resolve()
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != root]
    sys.path.insert(0, str(root / "ultralytics"))
    sys.path.insert(0, str(root / "sam3"))
    sys.path.insert(0, str(root / "sam2"))


configure_import_paths()

from sam2.build_sam import build_sam2_video_predictor  # noqa: E402
from sam3.model_builder import build_sam3_video_model  # noqa: E402
from ultralytics.models.sam.build_sam3 import build_interactive_sam3  # noqa: E402
from ultralytics.models.sam.predict import (  # noqa: E402
    SAM2Predictor,
    SAM2VideoPredictor,
    SAM3Predictor,
    SAM3VideoPredictor,
)


if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for this benchmark.")

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


SAM2_CFG_BY_WEIGHT = {
    "sam2.1_hiera_tiny.pt": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "sam2.1_hiera_small.pt": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "sam2.1_hiera_base_plus.pt": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "sam2.1_hiera_large.pt": "configs/sam2.1/sam2.1_hiera_l.yaml",
}

SAM2_BOX = np.array([870.0, 285.0, 1275.0, 719.0], dtype=np.float32)
VIDEO_PATH = ROOT / "examples" / "demo_vehicle.mp4"
FRAME_DIR = ROOT / "examples" / "demo_vehicle_frames"
SAM2_WEIGHT = ROOT / "weights" / "sam2.1_hiera_tiny.pt"
SAM3_WEIGHT = ROOT / "weights" / "sam3.pt"


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cudagraph_step_begin() -> None:
    mark_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None)
    if callable(mark_step):
        mark_step()


@contextlib.contextmanager
def autocast_if_needed(dtype: torch.dtype | None):
    if dtype is None:
        yield
    else:
        with torch.autocast("cuda", dtype=dtype):
            yield


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.mean(values) if values else 0.0


def round_dict(d: dict[str, Any], digits: int = 4) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, float):
            out[k] = round(v, digits)
        elif isinstance(v, dict):
            out[k] = round_dict(v, digits)
        else:
            out[k] = v
    return out


def ensure_weight_alias(src: Path, alias_name: str) -> Path:
    alias = src.parent / alias_name
    if alias.exists():
        return alias
    alias.symlink_to(src.name)
    return alias


SAM2_ULTRA_WEIGHT = ensure_weight_alias(SAM2_WEIGHT, "sam2.1_t.pt")


def ensure_frame_dir(video_path: Path, frame_dir: Path) -> list[Path]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(frame_dir.glob("*.jpg"))
    if existing:
        return existing

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out_path = frame_dir / f"{frame_idx:05d}.jpg"
        if not cv2.imwrite(str(out_path), frame):
            cap.release()
            raise RuntimeError(f"Failed to write frame {out_path}")
        frame_idx += 1
    cap.release()
    if frame_idx == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return sorted(frame_dir.glob("*.jpg"))


@dataclass
class RunMetrics:
    case: str
    model_family: str
    video_path: str
    frame_count: int
    video_width: int
    video_height: int
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    e2e_ms: float
    prompt_ms: float
    peak_vram_mb: float

    @property
    def preprocess_ms_per_frame(self) -> float:
        return self.preprocess_ms / max(self.frame_count, 1)

    @property
    def inference_ms_per_frame(self) -> float:
        return self.inference_ms / max(self.frame_count, 1)

    @property
    def postprocess_ms_per_frame(self) -> float:
        return self.postprocess_ms / max(self.frame_count, 1)

    @property
    def e2e_ms_per_frame(self) -> float:
        return self.e2e_ms / max(self.frame_count, 1)

    @property
    def fps(self) -> float:
        return 1000.0 * self.frame_count / max(self.e2e_ms, 1e-6)

    def to_summary(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "preprocess_ms_per_frame": self.preprocess_ms_per_frame,
                "inference_ms_per_frame": self.inference_ms_per_frame,
                "postprocess_ms_per_frame": self.postprocess_ms_per_frame,
                "e2e_ms_per_frame": self.e2e_ms_per_frame,
                "fps": self.fps,
            }
        )
        return round_dict(data)


@dataclass
class AggregatedMetrics:
    case: str
    model_family: str
    runs: int
    frame_count: int
    video_width: int
    video_height: int
    preprocess_ms_per_frame: float
    inference_ms_per_frame: float
    postprocess_ms_per_frame: float
    e2e_ms_per_frame: float
    fps: float
    prompt_ms: float
    peak_vram_mb: float

    def to_summary(self) -> dict[str, Any]:
        return round_dict(asdict(self))


class BenchmarkCase:
    def __init__(self, name: str, model_family: str):
        self.name = name
        self.model_family = model_family
        self.video_path = VIDEO_PATH
        self.frame_dir = FRAME_DIR
        self.frame_paths = ensure_frame_dir(self.video_path, self.frame_dir)
        self.video_width, self.video_height, self.video_frames = self._read_video_meta()

    def _read_video_meta(self) -> tuple[int, int, int]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video {self.video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return width, height, frames

    def warmup(self, warmup_frames: int) -> None:
        raise NotImplementedError

    def run_once(self) -> RunMetrics:
        raise NotImplementedError


class OfficialSAM2Case(BenchmarkCase):
    def __init__(self, name: str, autocast_dtype: torch.dtype | None, vos_optimized: bool):
        super().__init__(name=name, model_family="sam2")
        self.autocast_dtype = autocast_dtype
        self.vos_optimized = vos_optimized
        cfg = SAM2_CFG_BY_WEIGHT[SAM2_WEIGHT.name]
        self.predictor = build_sam2_video_predictor(
            cfg,
            str(SAM2_WEIGHT),
            device="cuda",
            vos_optimized=vos_optimized,
        )

    def _build_state(self) -> tuple[dict[str, Any], float]:
        if self.vos_optimized:
            cudagraph_step_begin()
        cuda_sync()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            state = self.predictor.init_state(video_path=str(self.frame_dir))
        cuda_sync()
        t1 = time.perf_counter()
        return state, (t1 - t0) * 1000.0

    @contextlib.contextmanager
    def _stage_timers(self):
        inference_ms = 0.0
        postprocess_ms = 0.0
        original_run = self.predictor._run_single_frame_inference
        original_post = self.predictor._get_orig_video_res_output

        def timed_run(*args, **kwargs):
            nonlocal inference_ms
            if self.vos_optimized:
                cudagraph_step_begin()
            cuda_sync()
            t0 = time.perf_counter()
            out = original_run(*args, **kwargs)
            cuda_sync()
            inference_ms += (time.perf_counter() - t0) * 1000.0
            return out

        def timed_post(*args, **kwargs):
            nonlocal postprocess_ms
            cuda_sync()
            t0 = time.perf_counter()
            out = original_post(*args, **kwargs)
            cuda_sync()
            postprocess_ms += (time.perf_counter() - t0) * 1000.0
            return out

        self.predictor._run_single_frame_inference = timed_run
        self.predictor._get_orig_video_res_output = timed_post
        try:
            yield lambda: (inference_ms, postprocess_ms)
        finally:
            self.predictor._run_single_frame_inference = original_run
            self.predictor._get_orig_video_res_output = original_post

    def _add_prompt(self, state: dict[str, Any]) -> float:
        if self.vos_optimized:
            cudagraph_step_begin()
        cuda_sync()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            self.predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=SAM2_BOX,
            )
        cuda_sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0

    def _propagate(self, state: dict[str, Any], max_frames: int | None = None) -> tuple[float, int]:
        frame_count = 0
        cuda_sync()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            iterator = self.predictor.propagate_in_video(
                inference_state=state,
                start_frame_idx=0,
                max_frame_num_to_track=max_frames,
                reverse=False,
            )
            for _ in iterator:
                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break
        cuda_sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0, frame_count

    def warmup(self, warmup_frames: int) -> None:
        state, _ = self._build_state()
        with self._stage_timers():
            self._add_prompt(state)
            self._propagate(state, max_frames=warmup_frames)

    def run_once(self) -> RunMetrics:
        state, preprocess_ms = self._build_state()
        with self._stage_timers() as get_stage_stats:
            prompt_ms = self._add_prompt(state)
            prop_ms, frame_count = self._propagate(state)
            inference_ms, postprocess_ms = get_stage_stats()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return RunMetrics(
            case=self.name,
            model_family=self.model_family,
            video_path=str(self.video_path),
            frame_count=frame_count,
            video_width=self.video_width,
            video_height=self.video_height,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            e2e_ms=preprocess_ms + prompt_ms + prop_ms,
            prompt_ms=prompt_ms,
            peak_vram_mb=peak_vram_mb,
        )


class OfficialSAM3Case(BenchmarkCase):
    def __init__(self, name: str, autocast_dtype: torch.dtype | None):
        super().__init__(name=name, model_family="sam3")
        self.autocast_dtype = autocast_dtype
        self.model = build_sam3_video_model(checkpoint_path=str(SAM3_WEIGHT), compile=False)
        self.predictor = self.model.tracker
        self.predictor.backbone = self.model.detector.backbone

    def _relative_box(self) -> np.ndarray:
        box = SAM2_BOX.copy()
        box[0::2] /= float(self.video_width)
        box[1::2] /= float(self.video_height)
        return box

    def _build_state(self) -> tuple[dict[str, Any], float]:
        cuda_sync()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            state = self.predictor.init_state(video_path=str(self.frame_dir), async_loading_frames=False)
        cuda_sync()
        t1 = time.perf_counter()
        return state, (t1 - t0) * 1000.0

    @contextlib.contextmanager
    def _stage_timers(self):
        inference_ms = 0.0
        postprocess_ms = 0.0
        original_run = self.predictor._run_single_frame_inference
        original_post = self.predictor._get_orig_video_res_output

        def timed_run(*args, **kwargs):
            nonlocal inference_ms
            cuda_sync()
            t0 = time.perf_counter()
            out = original_run(*args, **kwargs)
            cuda_sync()
            inference_ms += (time.perf_counter() - t0) * 1000.0
            return out

        def timed_post(*args, **kwargs):
            nonlocal postprocess_ms
            cuda_sync()
            t0 = time.perf_counter()
            out = original_post(*args, **kwargs)
            cuda_sync()
            postprocess_ms += (time.perf_counter() - t0) * 1000.0
            return out

        self.predictor._run_single_frame_inference = timed_run
        self.predictor._get_orig_video_res_output = timed_post
        try:
            yield lambda: (inference_ms, postprocess_ms)
        finally:
            self.predictor._run_single_frame_inference = original_run
            self.predictor._get_orig_video_res_output = original_post

    def _add_prompt(self, state: dict[str, Any]) -> float:
        rel_box = self._relative_box()
        cuda_sync()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            self.predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                box=rel_box,
            )
        cuda_sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0

    def _propagate(self, state: dict[str, Any], max_frames: int | None = None) -> tuple[float, int]:
        frame_count = 0
        cuda_sync()
        t0 = time.perf_counter()
        with autocast_if_needed(self.autocast_dtype):
            iterator = self.predictor.propagate_in_video(
                inference_state=state,
                start_frame_idx=0,
                max_frame_num_to_track=max_frames or self.video_frames,
                reverse=False,
                propagate_preflight=True,
                tqdm_disable=True,
            )
            for _ in iterator:
                frame_count += 1
                if max_frames is not None and frame_count >= max_frames:
                    break
        cuda_sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0, frame_count

    def warmup(self, warmup_frames: int) -> None:
        state, _ = self._build_state()
        with self._stage_timers():
            self._add_prompt(state)
            self._propagate(state, max_frames=warmup_frames)

    def run_once(self) -> RunMetrics:
        state, preprocess_ms = self._build_state()
        with self._stage_timers() as get_stage_stats:
            prompt_ms = self._add_prompt(state)
            prop_ms, frame_count = self._propagate(state)
            inference_ms, postprocess_ms = get_stage_stats()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return RunMetrics(
            case=self.name,
            model_family=self.model_family,
            video_path=str(self.video_path),
            frame_count=frame_count,
            video_width=self.video_width,
            video_height=self.video_height,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            e2e_ms=preprocess_ms + prompt_ms + prop_ms,
            prompt_ms=prompt_ms,
            peak_vram_mb=peak_vram_mb,
        )


class UltralyticsVideoCase(BenchmarkCase):
    predictor_cls: type[SAM2VideoPredictor | SAM3VideoPredictor]

    def __init__(self, name: str, model_family: str, predictor_cls: type, weight_path: Path, half: bool):
        super().__init__(name=name, model_family=model_family)
        self.predictor_cls = predictor_cls
        self.weight_path = weight_path
        self.half = half
        self.predictor = predictor_cls(overrides={"model": str(weight_path), "device": "cuda", "half": half, "verbose": False})
        model = None
        if model_family == "sam3":
            model = build_interactive_sam3(str(weight_path), compile=None, with_backbone=True)
        self.predictor.setup_model(model=model, verbose=False)
        image_size = self.predictor.model.image_size
        self.predictor.imgsz = (image_size, image_size)
        self.predictor._bb_feat_sizes = [
            [int(x / (self.predictor.stride * i)) for x in self.predictor.imgsz] for i in [1 / 4, 1 / 2, 1]
        ]
        self.predictor.dataset = SimpleNamespace(frame=0)

    def _prepare_prompt_arg(self):
        return SAM2_BOX.copy().tolist()

    def _reset_source_and_state(self) -> float:
        cuda_sync()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.predictor.inference_state = self.predictor._init_state(len(self.frame_paths))
        self.predictor.im = None
        self.predictor.features = None
        self.predictor.results = None
        self.predictor.batch = None
        if hasattr(self.predictor, "backbone_out"):
            self.predictor.backbone_out = None
        if hasattr(self.predictor, "reset_prompts"):
            self.predictor.reset_prompts()
        self.predictor.dataset.frame = 0
        cuda_sync()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0

    def _iterate_frames(self, max_frames: int | None = None) -> tuple[float, float, float, float, int]:
        fetch_ms = 0.0
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0
        frame_count = 0
        for frame_idx, frame_path in enumerate(self.frame_paths):
            if max_frames is not None and frame_count >= max_frames:
                break
            t_fetch0 = time.perf_counter()
            im0 = cv2.imread(str(frame_path))
            t_fetch1 = time.perf_counter()
            if im0 is None:
                raise RuntimeError(f"Failed to read frame {frame_path}")
            fetch_ms += (t_fetch1 - t_fetch0) * 1000.0
            self.predictor.dataset.frame = frame_idx
            batch = ([str(frame_path)], [im0], [f"frame {frame_idx}"])
            self.predictor.batch = batch
            _, im0s, _ = batch

            cuda_sync()
            t0 = time.perf_counter()
            im = self.predictor.preprocess(im0s)
            cuda_sync()
            t1 = time.perf_counter()
            preprocess_ms += (t1 - t0) * 1000.0

            kwargs = {}
            if frame_count == 0:
                kwargs["bboxes"] = [self._prepare_prompt_arg()]
            cuda_sync()
            t2 = time.perf_counter()
            preds = self.predictor.inference(im, **kwargs)
            cuda_sync()
            t3 = time.perf_counter()
            inference_ms += (t3 - t2) * 1000.0

            cuda_sync()
            t4 = time.perf_counter()
            self.predictor.postprocess(preds, im, im0s)
            cuda_sync()
            t5 = time.perf_counter()
            postprocess_ms += (t5 - t4) * 1000.0

            frame_count += 1
        return fetch_ms, preprocess_ms, inference_ms, postprocess_ms, frame_count

    def warmup(self, warmup_frames: int) -> None:
        self._reset_source_and_state()
        self._iterate_frames(max_frames=warmup_frames)
        self.predictor.inference_state = {}
        self.predictor.results = None
        self.predictor.im = None
        self.predictor.features = None
        if hasattr(self.predictor, "backbone_out"):
            self.predictor.backbone_out = None
        gc.collect()
        torch.cuda.empty_cache()

    def run_once(self) -> RunMetrics:
        setup_ms = self._reset_source_and_state()
        cuda_sync()
        t0 = time.perf_counter()
        fetch_ms, preprocess_ms, inference_ms, postprocess_ms, frame_count = self._iterate_frames()
        cuda_sync()
        t1 = time.perf_counter()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return RunMetrics(
            case=self.name,
            model_family=self.model_family,
            video_path=str(self.video_path),
            frame_count=frame_count,
            video_width=self.video_width,
            video_height=self.video_height,
            preprocess_ms=setup_ms + fetch_ms + preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            e2e_ms=(t1 - t0) * 1000.0 + setup_ms,
            prompt_ms=0.0,
            peak_vram_mb=peak_vram_mb,
        )


class UltralyticsSAM2Case(UltralyticsVideoCase):
    def __init__(self, name: str, half: bool):
        super().__init__(
            name=name,
            model_family="sam2",
            predictor_cls=SAM2VideoPredictor,
            weight_path=SAM2_ULTRA_WEIGHT,
            half=half,
        )


class UltralyticsSAM3Case(UltralyticsVideoCase):
    def __init__(self, name: str, half: bool):
        super().__init__(
            name=name,
            model_family="sam3",
            predictor_cls=SAM3VideoPredictor,
            weight_path=SAM3_WEIGHT,
            half=half,
        )


class UltralyticsFramePredictorCase(BenchmarkCase):
    def __init__(self, name: str, model_family: str, predictor_cls: type, weight_path: Path, half: bool):
        super().__init__(name=name, model_family=model_family)
        self.predictor_cls = predictor_cls
        self.weight_path = weight_path
        self.half = half
        self.predictor = predictor_cls(
            overrides={"model": str(weight_path), "device": "cuda", "half": half, "verbose": False}
        )
        model = None
        if model_family == "sam3":
            model = build_interactive_sam3(str(weight_path), compile=None, with_backbone=True)
        self.predictor.setup_model(model=model, verbose=False)
        image_size = self.predictor.model.image_size
        self.predictor.imgsz = (image_size, image_size)
        self.predictor.model.set_imgsz(self.predictor.imgsz)
        if hasattr(self.predictor, "_bb_feat_sizes"):
            self.predictor._bb_feat_sizes = [
                [int(x / (self.predictor.stride * i)) for x in self.predictor.imgsz] for i in [1 / 4, 1 / 2, 1]
            ]

    def warmup(self, warmup_frames: int) -> None:
        self._run_frames(max_frames=warmup_frames)
        self.predictor.im = None
        self.predictor.features = None
        gc.collect()
        torch.cuda.empty_cache()

    def _run_frames(self, max_frames: int | None = None) -> tuple[float, float, float, float, int]:
        fetch_ms = 0.0
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0
        frame_count = 0
        self.predictor.im = None
        self.predictor.features = None
        for frame_idx, frame_path in enumerate(self.frame_paths):
            if max_frames is not None and frame_count >= max_frames:
                break
            t_fetch0 = time.perf_counter()
            im0 = cv2.imread(str(frame_path))
            t_fetch1 = time.perf_counter()
            if im0 is None:
                raise RuntimeError(f"Failed to read frame {frame_path}")
            fetch_ms += (t_fetch1 - t_fetch0) * 1000.0

            batch = ([str(frame_path)], [im0], [f"frame {frame_idx}"])
            self.predictor.batch = batch
            _, im0s, _ = batch

            cuda_sync()
            t0 = time.perf_counter()
            im = self.predictor.preprocess(im0s)
            cuda_sync()
            t1 = time.perf_counter()
            preprocess_ms += (t1 - t0) * 1000.0

            cuda_sync()
            t2 = time.perf_counter()
            preds = self.predictor.inference(im, bboxes=[SAM2_BOX.tolist()])
            cuda_sync()
            t3 = time.perf_counter()
            inference_ms += (t3 - t2) * 1000.0

            cuda_sync()
            t4 = time.perf_counter()
            self.predictor.postprocess(preds, im, im0s)
            cuda_sync()
            t5 = time.perf_counter()
            postprocess_ms += (t5 - t4) * 1000.0
            frame_count += 1
        return fetch_ms, preprocess_ms, inference_ms, postprocess_ms, frame_count

    def run_once(self) -> RunMetrics:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cuda_sync()
        t0 = time.perf_counter()
        fetch_ms, preprocess_ms, inference_ms, postprocess_ms, frame_count = self._run_frames()
        cuda_sync()
        t1 = time.perf_counter()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return RunMetrics(
            case=self.name,
            model_family=self.model_family,
            video_path=str(self.video_path),
            frame_count=frame_count,
            video_width=self.video_width,
            video_height=self.video_height,
            preprocess_ms=fetch_ms + preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            e2e_ms=(t1 - t0) * 1000.0,
            prompt_ms=0.0,
            peak_vram_mb=peak_vram_mb,
        )


class UltralyticsSAM2TaskMapCase(UltralyticsFramePredictorCase):
    def __init__(self, name: str, half: bool):
        super().__init__(
            name=name,
            model_family="sam2",
            predictor_cls=SAM2Predictor,
            weight_path=SAM2_ULTRA_WEIGHT,
            half=half,
        )


class UltralyticsSAM3TaskMapCase(UltralyticsFramePredictorCase):
    def __init__(self, name: str, half: bool):
        super().__init__(
            name=name,
            model_family="sam3",
            predictor_cls=SAM3Predictor,
            weight_path=SAM3_WEIGHT,
            half=half,
        )


def aggregate_results(results: list[RunMetrics]) -> AggregatedMetrics:
    first = results[0]
    return AggregatedMetrics(
        case=first.case,
        model_family=first.model_family,
        runs=len(results),
        frame_count=first.frame_count,
        video_width=first.video_width,
        video_height=first.video_height,
        preprocess_ms_per_frame=mean(r.preprocess_ms_per_frame for r in results),
        inference_ms_per_frame=mean(r.inference_ms_per_frame for r in results),
        postprocess_ms_per_frame=mean(r.postprocess_ms_per_frame for r in results),
        e2e_ms_per_frame=mean(r.e2e_ms_per_frame for r in results),
        fps=mean(r.fps for r in results),
        prompt_ms=mean(r.prompt_ms for r in results),
        peak_vram_mb=max(r.peak_vram_mb for r in results),
    )


def default_case_factories(model_family: str):
    if model_family == "sam2":
        return [
            lambda: OfficialSAM2Case("official_fp32", autocast_dtype=None, vos_optimized=False),
            lambda: OfficialSAM2Case("official_bf16", autocast_dtype=torch.bfloat16, vos_optimized=False),
            lambda: OfficialSAM2Case("official_vos_bf16", autocast_dtype=torch.bfloat16, vos_optimized=True),
            lambda: UltralyticsSAM2TaskMapCase("ultralytics_taskmap_fp32", half=False),
            lambda: UltralyticsSAM2TaskMapCase("ultralytics_taskmap_fp16", half=True),
        ]
    if model_family == "sam3":
        return [
            lambda: OfficialSAM3Case("official_fp32", autocast_dtype=None),
            lambda: OfficialSAM3Case("official_bf16", autocast_dtype=torch.bfloat16),
            lambda: UltralyticsSAM3TaskMapCase("ultralytics_taskmap_fp32", half=False),
            lambda: UltralyticsSAM3TaskMapCase("ultralytics_taskmap_fp16", half=True),
        ]
    raise ValueError(model_family)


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


def run_suite(model_family: str, runs: int, warmup_frames: int) -> dict[str, Any]:
    suite_results: dict[str, Any] = {
        "model_family": model_family,
        "environment": collect_env(),
        "video_path": str(VIDEO_PATH),
        "warmup_frames": warmup_frames,
        "runs": runs,
        "cases": {},
    }

    for case_factory in default_case_factories(model_family):
        case = None
        try:
            case = case_factory()
            print(f"[{model_family}] warming up {case.name} ...", flush=True)
            case.warmup(warmup_frames)
            run_results: list[RunMetrics] = []
            for idx in range(runs):
                print(f"[{model_family}] run {idx + 1}/{runs} {case.name}", flush=True)
                run_results.append(case.run_once())
            suite_results["cases"][case.name] = {
                "status": "ok",
                "aggregate": aggregate_results(run_results).to_summary(),
                "runs": [r.to_summary() for r in run_results],
            }
        except Exception as exc:
            case_name = case.name if case is not None else getattr(case_factory, "__name__", "unknown_case")
            suite_results["cases"][case_name] = {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        finally:
            if case is not None:
                del case
            gc.collect()
            torch.cuda.empty_cache()
    return suite_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark official SAM2/SAM3 trackers against Ultralytics wrappers.")
    parser.add_argument("--model-family", choices=["sam2", "sam3", "all"], default="all")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark_results.json")
    args = parser.parse_args()

    families = ["sam2", "sam3"] if args.model_family == "all" else [args.model_family]
    out: dict[str, Any] = {"suites": {}}
    for family in families:
        out["suites"][family] = run_suite(family, runs=args.runs, warmup_frames=args.warmup_frames)

    args.output.write_text(json.dumps(round_dict(out, 4), indent=2), encoding="utf-8")
    print(json.dumps(round_dict(out, 4), indent=2))
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
