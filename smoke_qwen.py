# -*- coding: utf-8 -*-
"""
真实 Qwen 冒烟测试（不强制 Mock）。

默认: 纯文本 + qwen-plus（省 Token，验证 JSON/RAG/反思）
可选: 传入 --image 路径，自动切到 qwen-vl-plus（多模态）；VL 不可用时降级文本模型。

运行:
  python smoke_qwen.py
  python smoke_qwen.py --image path\\to\\scene.jpg
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def mask(key: str | None) -> str:
    if not key:
        return "(未设置)"
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}...{key[-4:]} (len={len(key)})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen / Qwen-VL 冒烟测试")
    parser.add_argument("--image", type=str, default=None, help="可选 RGB 现场图路径")
    parser.add_argument("--vision-model", help="显式指定视觉模型")
    parser.add_argument("--env-prefer-file", action="store_true", help="项目 .env 优先于已有环境变量")
    args = parser.parse_args()

    from adapters import QwenVLClient, load_local_env

    env_path = load_local_env(override=args.env_prefer_file)
    print("=== Qwen 冒烟测试 ===")
    print(f".env: {env_path or '(无)'}")
    print(f"DASHSCOPE_API_KEY: {'已设置' if os.getenv('DASHSCOPE_API_KEY') else '未设置'}")
    print(f"QWEN_BASE_URL:     {os.getenv('QWEN_BASE_URL', '(默认)')}")
    print(f"QWEN_TEXT_MODEL:   {os.getenv('QWEN_TEXT_MODEL') or os.getenv('QWEN_MODEL', 'qwen-plus')}")
    print(f"QWEN_VL_MODEL:     {os.getenv('QWEN_VL_MODEL', 'qwen-vl-plus')}")
    print(f"--image:           {args.image or '(无，走纯文本)'}")
    print()

    client = QwenVLClient(fallback_latency_sec=0.0, max_retries=1, timeout_sec=45.0, strict_vision=bool(args.image), vision_model=args.vision_model)
    print(f"客户端后端: {client.backend}")
    if client._client is None or str(client.backend).startswith("mock"):
        print("失败: 未能初始化真实客户端（无 Key 或 openai SDK 问题）。")
        return 1

    chosen, img = client.select_model(args.image)
    print(f"本次选用模型: {chosen} | 有效图片: {img}")
    if args.image and img is None:
        print(f"失败: 图片不存在或不可读 -> {args.image}。")
        return 1

    descriptor = "社交活动:双人拍照 | 布局:摄影师在左,被拍者在右,间距3.0m | 物理拓扑:摄影师背后空旷"
    l1 = "严禁穿越镜头视线走廊，优先从摄影师后方绕行；后方受阻则停等。"
    if args.image:
        descriptor = "测试图片中的社交场景，布局和活动请以图像为准；距离未知。"
        l1 = "礼貌通行，注意行人和手势；不确定时减速或停车。"
    l2 = None

    print("\n[0/2] 直连 API 探测 (_chat) ...")
    t_probe = time.perf_counter()
    try:
        raw = client._chat(
            system_prompt='只输出 JSON: {"ok":true}',
            user_prompt="健康检查：请返回 {\"ok\":true}",
            image_path=args.image,
        )
        print(f"  OK  {(time.perf_counter() - t_probe) * 1000.0:.0f} ms | model={client.model}")
        print(f"  raw = {raw[:200]!r}")
    except Exception as exc:
        print(f"  失败: {exc}")
        print("  常见原因: Key 无效、权限不足、模型名未开通、网络不通。")
        return 2

    print("\n[1/2] 调用 decide_social_action ...")
    t0 = time.perf_counter()
    direction, speed, reason = client.decide_social_action(
        descriptor, l1, l2, image_path=args.image
    )
    print(f"  OK  {(time.perf_counter() - t0) * 1000.0:.0f} ms | model={client.model}")
    print(f"  direction = {direction}")
    print(f"  speed     = {speed}")
    print(f"  reason    = {reason}")

    print("\n[2/2] 调用 reflect_on_anomaly ...")
    t1 = time.perf_counter()
    lesson = client.reflect_on_anomaly(
        descriptor=descriptor,
        failed_action="Move LEFT with SLOW_DOWN",
        anomaly_type="Proxemics_Violation",
        image_path=args.image,
    )
    print(f"  OK  {(time.perf_counter() - t1) * 1000.0:.0f} ms | model={client.model}")
    print(f"  lesson = {lesson}")

    print("\n冒烟通过: Key 可用于真实 VLM 决策与反思。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
