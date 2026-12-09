"""Frame-local person detection and tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from flowmetric.paths import weights_path


def apply_tracker_appearance_bonus(
    motion_distances: np.ndarray,
    embedding_distances: np.ndarray,
    *,
    proximity_mask: np.ndarray,
    max_embedding_distance: float,
    max_bonus: float = 0.01,
) -> np.ndarray:
    """Use appearance as a bounded tie-break without replacing motion cost."""
    result = np.asarray(motion_distances, dtype=float).copy()
    embeddings = np.asarray(embedding_distances, dtype=float)
    valid = proximity_mask & (embeddings <= max_embedding_distance)
    strength = np.clip(
        1.0 - embeddings / max(max_embedding_distance, 1e-12),
        0.0,
        1.0,
    )
    result[valid] = np.maximum(0.0, result[valid] - max_bonus * strength[valid])
    return result


@dataclass
class LocalPass:
    fps: float
    width: int
    height: int
    total: int
    dets: dict[int, list[tuple[int, np.ndarray, float]]] = field(default_factory=dict)
    sample_idx: list[int] = field(default_factory=list)
    sample_frames: list[np.ndarray] = field(default_factory=list)
    appearance_embeddings: dict[int, list[tuple[int, np.ndarray, float]]] = field(
        default_factory=dict
    )
    part_appearance_embeddings: dict[int, list[tuple[int, np.ndarray, float]]] = field(
        default_factory=dict
    )
    pose_attribute_embeddings: dict[int, list[tuple[int, np.ndarray, float]]] = field(
        default_factory=dict
    )
    segmented_attribute_embeddings: dict[int, list[tuple[int, np.ndarray, float]]] = field(
        default_factory=dict
    )
    _pair_constraints: tuple[set[tuple[int, int]], set[tuple[int, int]]] | None = field(
        default=None, repr=False
    )



def local_track(
    source: Path,
    *,
    model_name: str = "IDEA-Research/grounding-dino-tiny",
    conf: float = 0.25,
    iou: float = 0.5,
    tracker: str = "strongsort",
    sample_fps: float = 1.0,
    imgsz: int = 1280,
    device: str = "cpu",
    detector_prompt: str = "person.",
    appearance_model: Path | None = None,
    appearance_interval_s: float = 0.5,
    part_aware_appearance: bool = False,
    ensemble_appearance: bool = False,
    tracker_reid_model: str | Path | None = None,
) -> LocalPass:
    """Run Grounding DINO person detection and BoxMOT StrongSORT.

    iou and imgsz remain accepted for compatibility with older callers;
    Grounding DINO controls its own preprocessing and post-processing.
    StrongSORT always uses its own OSNet encoder, independently of Astra ReID.
    """
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from boxmot import ReIDConfig, create_tracker

    if tracker.lower().replace("-", "") != "strongsort":
        raise ValueError("FlowMetric currently supports BoxMOT tracker='strongsort' only")
    if not detector_prompt.strip():
        raise ValueError("detector_prompt must not be empty")
    if not 0.0 < conf < 1.0:
        raise ValueError("conf must be between 0 and 1")

    print(f"  loading Grounding DINO: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
    detector.to(device)
    detector.eval()

    reid_device = device
    reid_precision = "fp16" if str(device).startswith("cuda") else "fp32"
    reid = ReIDConfig(
        model=tracker_reid_model or "osnet-x0-25-msmt17",
        device=reid_device,
        precision=reid_precision,
        batch_size=32,
    )
    local_tracker = create_tracker("strongsort", reid=reid)

    appearance_encoder = None
    if appearance_model is not None:
        from flowmetric.identity.appearance import LocalAppearanceEncoder

        appearance_encoder = LocalAppearanceEncoder(appearance_model, device=device)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    local_pass = LocalPass(
        fps=fps,
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    step = max(1, int(round(fps / sample_fps))) if sample_fps > 0 else 0
    frame_index = 0
    last_appearance_frame: dict[int, int] = {}
    appearance_interval = max(1, int(round(fps * appearance_interval_s)))

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            inputs = processor(
                images=image,
                text=detector_prompt,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = detector(**inputs)
            predictions = processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs["input_ids"],
                threshold=conf,
                text_threshold=conf,
                target_sizes=[(height, width)],
            )[0]

            boxes = predictions["boxes"].detach().cpu().numpy()
            scores = predictions["scores"].detach().cpu().numpy()
            if len(boxes):
                detections = np.concatenate(
                    (
                        boxes.astype(np.float32),
                        scores.astype(np.float32).reshape(-1, 1),
                        np.zeros((len(boxes), 1), dtype=np.float32),
                    ),
                    axis=1,
                )
            else:
                detections = np.empty((0, 6), dtype=np.float32)

            tracked = local_tracker.update(detections, frame)
            tracked = (
                np.asarray(tracked, dtype=np.float32)
                if tracked is not None
                else np.empty((0, 8), dtype=np.float32)
            )
            frame_detections: list[tuple[int, np.ndarray, float]] = []
            if tracked.size:
                for row in tracked.reshape((-1, tracked.shape[-1])):
                    if len(row) < 6:
                        continue
                    track_id = int(row[4])
                    box = row[:4].astype(float)
                    score = float(row[5])
                    frame_detections.append((track_id, box, score))
            local_pass.dets[frame_index] = frame_detections

            if appearance_encoder is not None and frame_detections:
                selected = [
                    detection
                    for detection in frame_detections
                    if frame_index - last_appearance_frame.get(
                        detection[0], -appearance_interval
                    ) >= appearance_interval
                ]
                if selected:
                    selected_boxes = np.stack([detection[1] for detection in selected])
                    visibility_quality = np.ones(len(selected), dtype=float)
                    part_embeddings = None
                    if part_aware_appearance or ensemble_appearance:
                        full_embeddings, part_embeddings, visibility_quality = (
                            appearance_encoder.encode_full_and_part_aware(
                                frame,
                                selected_boxes,
                                [
                                    [
                                        other_box
                                        for other_id, other_box, _ in frame_detections
                                        if other_id != track_id
                                    ]
                                    for track_id, _, _ in selected
                                ],
                            )
                        )
                        embeddings = (
                            full_embeddings if ensemble_appearance else part_embeddings
                        )
                    else:
                        embeddings = appearance_encoder.encode(frame, selected_boxes)
                    secondary_embeddings = (
                        part_embeddings
                        if ensemble_appearance and part_embeddings is not None
                        else [None] * len(selected)
                    )
                    frame_area = max(float(frame.shape[0] * frame.shape[1]), 1.0)
                    for (
                        (track_id, box, confidence),
                        embedding,
                        secondary_embedding,
                        visibility,
                    ) in zip(
                        selected,
                        embeddings,
                        secondary_embeddings,
                        visibility_quality,
                    ):
                        box_area = max(
                            0.0,
                            float((box[2] - box[0]) * (box[3] - box[1])),
                        )
                        size_quality = min(np.sqrt(box_area / frame_area) / 0.2, 1.0)
                        primary_visibility = 1.0 if ensemble_appearance else visibility
                        quality = float(
                            confidence
                            * (0.5 + 0.5 * size_quality)
                            * (0.5 + 0.5 * primary_visibility)
                        )
                        local_pass.appearance_embeddings.setdefault(track_id, []).append(
                            (frame_index, embedding, quality)
                        )
                        if secondary_embedding is not None:
                            secondary_quality = float(
                                confidence
                                * (0.5 + 0.5 * size_quality)
                                * (0.5 + 0.5 * visibility)
                            )
                            local_pass.part_appearance_embeddings.setdefault(
                                track_id, []
                            ).append(
                                (frame_index, secondary_embedding, secondary_quality)
                            )
                        last_appearance_frame[track_id] = frame_index

            if step and frame_index % step == 0:
                local_pass.sample_idx.append(frame_index)
                local_pass.sample_frames.append(frame.copy())
            frame_index += 1
            if frame_index % 50 == 0:
                print(f"  local: {frame_index}/{local_pass.total} frames")
    finally:
        capture.release()

    local_pass.total = frame_index
    return local_pass
