"""离线 RGB 感知：YOLO 人框 + CLIP 十类零样本；距离与拓扑仅来自显式传感器输入。"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from social_nav_mvp import SensorSnapshot

LABELS = {
    "双人拍照空旷": ("A photo of two people taking a picture of each other in an open hallway.", "A person photographs another person with a phone in the middle of a wide corridor.", "Two people taking pictures together in a spacious university hallway."),
    "双人拍照贴墙": ("A photo of two people taking a picture close to a hallway wall.", "Two people pose for a photo beside a corridor wall.", "People taking a photo near the wall of a university corridor."),
    "走廊单人迎面": ("A person walking toward the camera in a hallway.", "One pedestrian approaches the viewer along a corridor.", "A single person coming toward the camera in a university hallway."),
    "走廊多人迎面": ("Several people walking toward the camera in a hallway.", "Two pedestrians approach the viewer in a corridor.", "A group of people walking towards the camera in a university hall."),
    "狭窄门洞单人": ("A person standing in a narrow doorway in a hallway.", "One person in a narrow classroom entrance viewed from the corridor.", "A single pedestrian occupies a narrow door opening."),
    "狭窄门洞多人": ("Several people standing in a narrow doorway.", "Two people occupy a narrow door opening in a hallway.", "Multiple pedestrians at a narrow classroom entrance."),
    "行人举手停止": ("A person facing the camera raising an open hand to signal stop.", "A person holds up an open palm toward the viewer asking them to stop.", "A pedestrian makes a stop gesture with an upraised hand in a corridor."),
    "行人交谈": ("Two people talking together in a hallway.", "Two people having a conversation in a university corridor.", "Pedestrians face each other while talking in a hallway."),
    "行人横穿": ("A person walking across the hallway from one side to the other.", "A pedestrian crosses the corridor sideways in front of the camera.", "A person walking laterally across a university hallway."),
    "空走廊": ("An empty university hallway with no people.", "An unoccupied university corridor with nobody in sight.", "A school hallway with no pedestrians present."),
}


@dataclass
class PerceptionResult:
    snapshot: SensorSnapshot
    persons: list[dict[str, Any]]
    clip_scores: dict[str, float]
    clip_top1_label: str
    clip_top1_score: float
    clip_top2_label: str
    clip_top2_score: float
    clip_margin: float
    prompt_mode: str
    elapsed_ms: float
    image_read_ms: float
    yolo_pipeline_ms: float
    yolo_inference_ms: float | None
    clip_preprocess_ms: float
    clip_inference_ms: float
    assembly_ms: float
    sensor_source: str


class PerceptionA1:
    def __init__(self, device: str = "cpu", yolo_weights: str = "yolov8n.pt",
                 clip_model: str = "ViT-B-32", clip_pretrained: str = "laion2b_s34b_b79k",
                 prompt_mode: str = "ensemble"):
        import torch
        import open_clip
        from ultralytics import YOLO

        self.torch = torch
        if prompt_mode not in {"single", "ensemble"}:
            raise ValueError("prompt_mode 必须为 single 或 ensemble")
        self.prompt_mode = prompt_mode
        self.device = torch.device(device)
        self.yolo = YOLO(yolo_weights)
        cached_clip = Path(__file__).resolve().parent / ".cache" / "clip" / "laion2b_s34b_b79k.bin"
        clip_pretrained = os.getenv("SOCIAL_NAV_CLIP_WEIGHTS") or (
            str(cached_clip) if clip_pretrained == "laion2b_s34b_b79k" and cached_clip.is_file() else clip_pretrained
        )
        self.clip, _, self.preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained, device=self.device
        )
        self.clip.eval()
        tokenizer = open_clip.get_tokenizer(clip_model)
        with torch.inference_mode():
            prompts = [prompt for variants in LABELS.values()
                       for prompt in (variants[:1] if prompt_mode == "single" else variants)]
            text = self.clip.encode_text(tokenizer(prompts).to(self.device))
            text = text / text.norm(dim=-1, keepdim=True)
            count = 1 if prompt_mode == "single" else 3
            text = text.reshape(len(LABELS), count, -1).mean(dim=1)
            self.text_features = text / text.norm(dim=-1, keepdim=True)
        self._sync()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def process(self, image_path: str | Path, sensors: dict[str, Any] | None = None) -> PerceptionResult:
        """耗时包括读图、预处理、两个模型推理和填表，不包括模型加载和缓存路由。"""
        t0 = time.perf_counter()
        path = Path(image_path).resolve(strict=True)
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        width, height = rgb.size
        read_end = time.perf_counter()
        # Ultralytics 的 ndarray 输入按 OpenCV 的 BGR 约定处理。
        bgr = np.asarray(rgb)[:, :, ::-1].copy()
        result = self.yolo.predict(source=bgr, classes=[0], device=str(self.device),
                                   imgsz=640, verbose=False)[0]
        self._sync()
        yolo_end = time.perf_counter()
        persons = []
        for box in result.boxes:
            xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]
            center_x = (xyxy[0] + xyxy[2]) / (2 * width)
            persons.append({"xyxy": xyxy, "confidence": round(float(box.conf[0]), 4),
                            "position": "左" if center_x < 1/3 else "右" if center_x > 2/3 else "中"})
        prep_start = time.perf_counter()
        clip_input = self.preprocess(rgb).unsqueeze(0).to(self.device)
        self._sync()
        prep_end = time.perf_counter()
        with self.torch.inference_mode():
            image_features = self.clip.encode_image(clip_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            scores = (image_features @ self.text_features.T)[0].float().cpu().tolist()
        self._sync()
        clip_end = time.perf_counter()
        score_map = {name: float(score) for name, score in zip(LABELS, scores)}
        ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
        (label, top1), (top2_label, top2) = ranked[:2]
        margin = top1 - top2
        sensors = sensors or {}
        source = str(sensors.get("source", "未提供"))
        distance = sensors.get("min_human_dist_m")
        dist_text = f"最近行人距离{float(distance):.2f}m（{source}）" if distance is not None else "行人距离未知"
        positions = ",".join(p["position"] for p in persons) or "无"
        layout = f"检测人数{len(persons)};图像位置:{positions};{dist_text}"
        topology = str(sensors.get("topology_desc", "未知（未提供雷达/深度）")) + f"（来源:{source}）"
        snap = SensorSnapshot(label, layout, topology, image_ref=str(path), clip_margin=margin,
                              person_count=len(persons))
        self._sync()
        end = time.perf_counter()
        return PerceptionResult(snap, persons, score_map, label, top1, top2_label, top2,
                                margin, self.prompt_mode, (end - t0) * 1000,
                                (read_end - t0) * 1000, (yolo_end - read_end) * 1000,
                                float(result.speed["inference"]) if result.speed.get("inference") is not None else None,
                                (prep_end - prep_start) * 1000,
                                (clip_end - prep_end) * 1000,
                                ((prep_start - yolo_end) + (end - clip_end)) * 1000, source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompt-mode", choices=["single", "ensemble"], default="ensemble")
    parser.add_argument("--sensors", help="传感器字典 JSON；模拟数据须注明 source")
    args = parser.parse_args()
    sensors = json.loads(Path(args.sensors).read_text(encoding="utf-8")) if args.sensors else None
    print(json.dumps(asdict(PerceptionA1(device=args.device, prompt_mode=args.prompt_mode).process(args.image, sensors)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
