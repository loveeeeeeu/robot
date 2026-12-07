# -*- coding: utf-8 -*-
"""检查本地环境变量 / .env 与 adapters 后端状态（不会完整打印密钥）。"""

from __future__ import annotations

import os
from pathlib import Path


def mask(key: str | None) -> str:
    if not key:
        return "(未设置)"
    if len(key) <= 10:
        return "***"
    return f"{key[:6]}...{key[-4:]} (len={len(key)})"


def main() -> None:
    from adapters import load_local_env, BgeFaissEmbedder, QwenVLClient, calibrate_hit_threshold

    env_path = load_local_env()
    print("=== 环境配置检查 ===")
    print(f".env 文件: {env_path if env_path else '(不存在，仅用系统/进程环境变量)'}")
    print(f"DASHSCOPE_API_KEY: {mask(os.getenv('DASHSCOPE_API_KEY'))}")
    print(f"OPENAI_API_KEY:    {mask(os.getenv('OPENAI_API_KEY'))}")
    print(f"QWEN_BASE_URL:     {os.getenv('QWEN_BASE_URL', '(默认百炼兼容地址)')}")
    print(f"QWEN_TEXT_MODEL:   {os.getenv('QWEN_TEXT_MODEL') or os.getenv('QWEN_MODEL', 'qwen-plus')}")
    print(f"QWEN_VL_MODEL:     {os.getenv('QWEN_VL_MODEL', 'qwen-vl-plus')}")
    print()

    emb = BgeFaissEmbedder()
    print(f"向量后端: {getattr(emb, 'backend', '?')}  dim={getattr(emb, 'dim', '?')}")
    cal = calibrate_hit_threshold(emb)
    print(f"θ_hit 建议: {cal['suggested_theta_hit']} | needs_bge_recalibration={cal['needs_bge_recalibration']}")
    print(f"  note: {cal['bge_note']}")

    vlm = QwenVLClient(fallback_latency_sec=0.01)
    print(f"VLM 后端:  {vlm.backend}")
    m_text, _ = vlm.select_model(None)
    m_vl, _ = vlm.select_model("___not_a_real_file__.jpg")
    print(f"无图选用:  {m_text}")
    print(f"无效图路径选用: {m_vl}（应与无图相同）")
    if vlm.backend.startswith("mock"):
        print("提示: VLM 仍在 Mock。请确认 Key 有效。")
    else:
        print("提示: 客户端已初始化。真图阶段用: python smoke_qwen.py --image your.jpg")


if __name__ == "__main__":
    main()
