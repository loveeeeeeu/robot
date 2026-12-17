# -*- coding: utf-8 -*-
"""
阶段 1 中层适配器：真实向量检索 / VLM / 持久化 / CSV 埋点

- BgeFaissEmbedder : 加载 BAAI/bge-small-zh-v1.5；失败时直接报错
- FaissSemanticCacheStore / FaissDualLayerMemoryStore : 优先 faiss.IndexFlatIP，否则纯 NumPy
- QwenVLClient : OpenAI 兼容 API（百炼 / vLLM）；无 Key 时回退 MockVLMClient
- MemoryPersistence : JSON 落盘语义缓存 + L2
- DecisionCsvLogger : 决策耗时 / HIT-MISS / 异常类型 CSV
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from social_nav_mvp import (
    AsyncReflectionAgent,
    BaseEmbedder,
    BaseVLMClient,
    CacheEntry,
    DualLayerMemoryStore,
    ExecutionMonitorAgent,
    MemoryRule,
    MockVLMClient,
    PerceptionRouterAgent,
    SemanticCacheStore,
    SocialAction,
    SocialDecisionAgent,
    SocialNavMultiAgentSystem,
)


# ==============================================================================
# 本地 .env 加载（不覆盖已存在的进程/系统环境变量）
# ==============================================================================

def load_local_env(env_path: str | Path | None = None, override: bool = False) -> Path | None:
    """从项目 `.env` 读配置；默认保留已有环境变量，可显式选择文件优先。"""
    path = Path(env_path) if env_path else Path(__file__).resolve().parent / ".env"
    if not path.exists():
        return None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and (override or key not in os.environ):
            os.environ[key] = value
    return path


# 导入本模块时即尝试加载，便于 unittest / 脚本直接使用
load_local_env()


# ==============================================================================
# 向量工具
# ==============================================================================

def dense_to_dict(vec: np.ndarray) -> Dict[str, float]:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    return {str(i): float(v) for i, v in enumerate(flat)}


def dict_to_dense(vec: Dict[str, float], dim: Optional[int] = None) -> np.ndarray:
    if not vec:
        return np.zeros(dim or 0, dtype=np.float32)
    if dim is None:
        dim = max(int(k) for k in vec.keys()) + 1
    arr = np.zeros(dim, dtype=np.float32)
    for k, v in vec.items():
        idx = int(k)
        if 0 <= idx < dim:
            arr[idx] = float(v)
    return arr


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


# ==============================================================================
# 1. 真实 / 本地稠密向量化器
# ==============================================================================

class LocalTopologyDenseEmbedder(BaseEmbedder):
    """
    零模型下载的本地稠密编码器（任务允许的「本地轻量 Embedding」回退）：
    固定维度哈希袋 + 社交活动/物理拓扑强加权，保证：
      - 同拓扑微变布局 -> 高相似
      - 拓扑突变 -> 相似显著下降
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _hash_bucket(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % self.dim

    def encode(self, text: str) -> Dict[str, float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"\s+", "", text)

        for i in range(max(0, len(cleaned) - 1)):
            gram = cleaned[i:i + 2]
            vec[self._hash_bucket(f"G:{gram}")] += 1.0

        for seg in text.split("|"):
            seg_clean = re.sub(r"\s+", "", seg)
            if "物理拓扑:" in seg_clean:
                val = seg_clean.split("物理拓扑:")[-1]
                for i in range(max(0, len(val) - 1)):
                    vec[self._hash_bucket(f"TOPO:{val[i:i+2]}")] += 4.0
                vec[self._hash_bucket(f"TOPO_FULL:{val}")] += 6.0
            elif "社交活动:" in seg_clean:
                val = seg_clean.split("社交活动:")[-1]
                for i in range(max(0, len(val) - 1)):
                    vec[self._hash_bucket(f"ACT:{val[i:i+2]}")] += 3.0
                vec[self._hash_bucket(f"ACT_FULL:{val}")] += 5.0

        return dense_to_dict(l2_normalize(vec))


class BgeFaissEmbedder(BaseEmbedder):
    """
    sentence-transformers + BAAI/bge-small-zh-v1.5；加载失败直接报错。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self.backend = "uninitialized"
        self.dim = 384
        self._try_load_bge()
        if self._model is None:
            raise RuntimeError(f"无法加载真实嵌入模型 {model_name}；请检查依赖、权重和网络。")

    def _try_load_bge(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError:
            print("[adapters] sentence-transformers 未安装。")
            return
        try:
            kwargs = {}
            if self.device:
                kwargs["device"] = self.device
            self._model = SentenceTransformer(self.model_name, **kwargs)
            probe = self._model.encode(["探测"], normalize_embeddings=True)
            self.dim = int(np.asarray(probe).shape[-1])
            self.backend = f"bge:{self.model_name}"
            print(f"[adapters] 已加载真实向量模型: {self.backend} (dim={self.dim})")
        except Exception as exc:
            self._model = None
            print(f"[adapters] BGE 加载失败 ({exc})。")

    def encode(self, text: str) -> Dict[str, float]:
        if self._model is None:
            raise RuntimeError("真实 BGE 模型未加载")
        emb = self._model.encode([text], normalize_embeddings=True)
        return dense_to_dict(np.asarray(emb[0], dtype=np.float32))


# ==============================================================================
# 2. FAISS / NumPy 语义缓存与双层记忆
# ==============================================================================

class _FlatIPIndex:
    """faiss.IndexFlatIP 的薄封装；无 faiss 时用 NumPy 内积暴力检索。"""

    def __init__(self, dim: int):
        self.dim = dim
        self._faiss = None
        self._vectors: List[np.ndarray] = []
        try:
            import faiss  # type: ignore

            self._faiss = faiss.IndexFlatIP(dim)
            self.backend = "faiss.IndexFlatIP"
        except ImportError:
            self.backend = "numpy.FlatIP"

    def reset(self) -> None:
        self._vectors.clear()
        if self._faiss is not None:
            import faiss  # type: ignore

            self._faiss = faiss.IndexFlatIP(self.dim)

    def add(self, vec: np.ndarray) -> None:
        row = l2_normalize(vec.reshape(1, -1).astype(np.float32))
        if self._faiss is not None:
            self._faiss.add(row)
        self._vectors.append(row.reshape(-1))

    def search(self, query: np.ndarray, k: int = 1) -> Tuple[float, int]:
        if not self._vectors:
            return 0.0, -1
        q = l2_normalize(query.reshape(1, -1).astype(np.float32))
        k = min(k, len(self._vectors))
        if self._faiss is not None and self._faiss.ntotal > 0:
            scores, idxs = self._faiss.search(q, k)
            return float(scores[0][0]), int(idxs[0][0])
        mat = np.stack(self._vectors, axis=0)
        scores = (mat @ q.reshape(-1))
        best = int(np.argmax(scores))
        return float(scores[best]), best

    def __len__(self) -> int:
        return len(self._vectors)


class FaissSemanticCacheStore(SemanticCacheStore):
    """用 IndexFlatIP 加速语义缓存检索，接口兼容 SemanticCacheStore。"""

    def __init__(self, embedder: BaseEmbedder, hit_threshold: float = 0.90, dim: int = 384,
                 require_same_activity: bool = False):
        super().__init__(embedder, hit_threshold=hit_threshold)
        self.dim = getattr(embedder, "dim", dim)
        self._index = _FlatIPIndex(self.dim)
        self._id_by_row: List[str] = []
        self.require_same_activity = require_same_activity
        print(f"[adapters] SemanticCache 检索后端: {self._index.backend}")

    def _rebuild_index(self) -> None:
        self._index.reset()
        self._id_by_row = []
        for eid, entry in self._entries.items():
            self._index.add(dict_to_dense(entry.vector, self.dim))
            self._id_by_row.append(eid)

    def query(self, query_vec: Dict[str, float]) -> Tuple[Optional[CacheEntry], float]:
        with self._lock:
            if not self._entries:
                return None, 0.0
            score, row = self._index.search(dict_to_dense(query_vec, self.dim), k=1)
            if row < 0:
                return None, 0.0
            eid = self._id_by_row[row]
            entry = self._entries[eid]
            min_verified = int(getattr(self, "min_verified_to_hit", 1))
            if score >= self.hit_threshold and entry.verified_count >= min_verified:
                return entry, score
            return None, score

    def upsert_verified(self, descriptor: str, vec: Dict[str, float], action: SocialAction) -> str:
        with self._lock:
            q = dict_to_dense(vec, self.dim)
            if self._entries:
                score, row = self._index.search(q, k=1)
                if row >= 0 and score >= 0.98 and self.accept_descriptor(descriptor, self._entries[self._id_by_row[row]]):
                    eid = self._id_by_row[row]
                    entry = self._entries[eid]
                    entry.verified_count += 1
                    entry.action = SocialAction(
                        direction=action.direction, speed=action.speed,
                        target_v=action.target_v, target_w=action.target_w,
                        source="FAST_CACHE", reason=f"复用已验证经验 [{eid}]",
                        maneuver=action.maneuver,
                    )
                    return eid
            self._counter += 1
            eid = f"CACHE_{self._counter:03d}"
            cached_action = SocialAction(
                direction=action.direction,
                speed=action.speed,
                target_v=action.target_v,
                target_w=action.target_w,
                source="FAST_CACHE",
                maneuver=action.maneuver,
                reason=f"复用已验证经验 [{eid}]",
            )
            self._entries[eid] = CacheEntry(
                entry_id=eid,
                descriptor=descriptor,
                vector=vec,
                action=cached_action,
            )
            self._index.add(q)
            self._id_by_row.append(eid)
            return eid

    @staticmethod
    def scene_fields(text: str) -> tuple:
        parts = text.split(" | ")
        count = re.search(r"检测人数(\d+)", text)
        topology = next((p for p in parts if p.startswith("物理拓扑:")), None)
        return (parts[0], count.group(1) if count else None, topology)

    def accept_descriptor(self, descriptor: str, entry: CacheEntry) -> bool:
        """严格模式要求活动、人数和拓扑一致；仍不能证明动作可复用。"""
        return not self.require_same_activity or self.scene_fields(descriptor) == self.scene_fields(entry.descriptor)

    def evict(self, entry_id: str) -> bool:
        with self._lock:
            if entry_id not in self._entries:
                return False
            del self._entries[entry_id]
            self._rebuild_index()
            return True

    def export_state(self) -> Dict[str, Any]:
        with self._lock:
            items = []
            for entry in self._entries.values():
                items.append(
                    {
                        "entry_id": entry.entry_id,
                        "descriptor": entry.descriptor,
                        "vector": entry.vector,
                        "verified_count": entry.verified_count,
                        "created_at": entry.created_at,
                        "action": {
                            "direction": entry.action.direction,
                            "speed": entry.action.speed,
                            "target_v": entry.action.target_v,
                            "target_w": entry.action.target_w,
                            "source": entry.action.source,
                            "reason": entry.action.reason,
                            "maneuver": entry.action.maneuver,
                        },
                    }
                )
            return {"counter": self._counter, "hit_threshold": self.hit_threshold, "entries": items}

    def import_state(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self._entries.clear()
            self._counter = int(state.get("counter", 0))
            for item in state.get("entries", []):
                act = item["action"]
                action = SocialAction(
                    direction=act["direction"],
                    speed=act["speed"],
                    target_v=float(act["target_v"]),
                    target_w=float(act["target_w"]),
                    source=act.get("source", "FAST_CACHE"),
                    reason=act.get("reason", ""),
                    maneuver=act.get("maneuver"),
                )
                eid = item["entry_id"]
                self._entries[eid] = CacheEntry(
                    entry_id=eid,
                    descriptor=item["descriptor"],
                    vector={str(k): float(v) for k, v in item["vector"].items()},
                    action=action,
                    verified_count=int(item.get("verified_count", 1)),
                    created_at=float(item.get("created_at", time.time())),
                )
            self._rebuild_index()


class FaissDualLayerMemoryStore(DualLayerMemoryStore):
    """L1/L2 检索同样走 FlatIP；并支持 L2 导出导入。"""

    def __init__(self, embedder: BaseEmbedder, dim: int = 384):
        self.dim = getattr(embedder, "dim", dim)
        self._l2_index = _FlatIPIndex(self.dim)
        self._l2_row_ids: List[str] = []
        super().__init__(embedder)
        print(f"[adapters] DualLayerMemory 检索后端: {self._l2_index.backend}")

    def _rebuild_l2_index(self) -> None:
        self._l2_index.reset()
        self._l2_row_ids = []
        for lesson in self._l2_lessons:
            self._l2_index.add(dict_to_dense(lesson.vector, self.dim))
            self._l2_row_ids.append(lesson.rule_id)

    def retrieve_top1_each(
        self, query_vec: Dict[str, float], l2_threshold: float = 0.45, *, scene=None
    ) -> Tuple[Optional[MemoryRule], Optional[MemoryRule]]:
        with self._lock:
            best_l1 = max(
                self._l1_rules,
                key=lambda r: self.embedder.cosine_similarity(query_vec, r.vector),
                default=None,
            )
            best_l2: Optional[MemoryRule] = None
            # 优先 VERIFIED；无匹配时才试用 CANDIDATE（由执行反馈转正或作废）；REJECTED 永不检索。
            for wanted in ("VERIFIED", "CANDIDATE"):
                pool = [x for x in self._l2_lessons if getattr(x, "status", "VERIFIED") == wanted]
                if scene is not None:
                    fields = FaissSemanticCacheStore.scene_fields(scene)
                    pool = [x for x in pool if fields[1] not in (None, "0")
                            and fields == FaissSemanticCacheStore.scene_fields(x.scene_key)]
                if not pool:
                    continue
                scored = [(self.embedder.cosine_similarity(query_vec, x.vector), x) for x in pool]
                score, lesson = max(scored, key=lambda item: item[0])
                if score >= l2_threshold:
                    best_l2 = lesson
                    break
            return best_l1, best_l2

    def set_l2_status(self, rule_id: str, status: str) -> bool:
        with self._lock:
            for lesson in self._l2_lessons:
                if lesson.rule_id == rule_id:
                    lesson.status = status
                    return True
        return False

    def add_l2_lesson(
        self,
        scene_descriptor: str,
        lesson_content: str,
        status: str = "CANDIDATE",
    ) -> str:
        with self._lock:
            rid = f"L2_{len(self._l2_lessons) + 1:02d}"
            lesson = MemoryRule(
                rule_id=rid,
                layer="L2_DYNAMIC",
                scene_key=scene_descriptor,
                content=lesson_content,
                vector=self.embedder.encode(scene_descriptor + " " + lesson_content),
                status=status,
            )
            self._l2_lessons.append(lesson)
            self._l2_index.add(dict_to_dense(lesson.vector, self.dim))
            self._l2_row_ids.append(rid)
            return rid

    def export_l2(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "rule_id": r.rule_id,
                    "layer": r.layer,
                    "scene_key": r.scene_key,
                    "content": r.content,
                    "vector": r.vector,
                    "status": getattr(r, "status", "VERIFIED"),
                }
                for r in self._l2_lessons
            ]

    def import_l2(self, lessons: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._l2_lessons = []
            for item in lessons:
                self._l2_lessons.append(
                    MemoryRule(
                        rule_id=item["rule_id"],
                        layer=item.get("layer", "L2_DYNAMIC"),
                        scene_key=item["scene_key"],
                        content=item["content"],
                        vector={str(k): float(v) for k, v in item["vector"].items()},
                        status=item.get("status", "VERIFIED"),
                    )
                )
            self._rebuild_l2_index()


# ==============================================================================
# 3. Qwen-VL 客户端（JSON 约束 + 正则兜底 + 超时重试/降级 + 可选真图）
# ==============================================================================

def retryable_vlm_error(exc):
    """Local contention, quota, validation and malformed output need no replay."""
    status = getattr(exc, "status_code", None)
    if getattr(exc, "code", None) == "server_busy" or "server_busy" in str(exc).lower():
        return False
    if isinstance(status, int):
        return 500 <= status < 600
    from openai import APIConnectionError
    import httpx
    return isinstance(exc, (TimeoutError, ConnectionError, APIConnectionError,
                            httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))


class QwenVLClient(BaseVLMClient):
    """
    通过 OpenAI 兼容接口调用阿里云百炼 Qwen / Qwen-VL。

    模型策略:
      - 无图: 使用 text_model（默认 qwen-plus）省 Token
      - 有图: 使用 vision_model（默认 qwen-vl-plus，可用 QWEN_VL_MODEL 覆盖）
      - 图片路径无效时自动退回纯文本模型

    环境变量:
      DASHSCOPE_API_KEY / OPENAI_API_KEY
      QWEN_BASE_URL
      QWEN_TEXT_MODEL 或 QWEN_MODEL（无图默认）
      QWEN_VL_MODEL（有图默认 qwen-vl-plus）
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        vision_model: Optional[str] = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
        fallback_latency_sec: float = 0.08,
        strict_vision: bool = False,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv(
            "QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.text_model = (
            model
            or os.getenv("QWEN_TEXT_MODEL")
            or os.getenv("QWEN_MODEL")
            or "qwen-plus"
        )
        self.vision_model = vision_model or os.getenv("QWEN_VL_MODEL") or "qwen-vl-plus"
        self.model = self.text_model  # 兼容旧字段：表示「最近一次实际选用的模型」
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._request_context = threading.local()
        self.strict_vision = strict_vision
        self._client = None
        self.backend = "mock_fallback"
        self._fallback = MockVLMClient(simulated_latency_sec=fallback_latency_sec)
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key:
            print("[adapters] 未检测到 API Key，QwenVLClient 降级为 MockVLMClient。")
            return
        try:
            import httpx
            from openai import DefaultHttpxClient, OpenAI  # type: ignore
            if DefaultHttpxClient.__mro__[1].__module__.split(".")[0]=="httpx2":
                import httpx2 as httpx
            self._timeout_factory=httpx.Timeout

            # Local TUN proxies flap when Docker reconfigures networks; a fresh connect can hang ~10s.
            # Retries are owned by the explicit loop in _chat, including zero-retry pilots.
            connect_s = float(os.getenv("QWEN_CONNECT_TIMEOUT_S", "4.0"))
            keepalive_s = float(os.getenv("QWEN_KEEPALIVE_S", "90.0"))
            self._client = OpenAI(
                api_key=self.api_key,
                max_retries=0,
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout_sec, connect=connect_s),
                http_client=DefaultHttpxClient(limits=httpx.Limits(keepalive_expiry=keepalive_s)),
            )
            self.backend = f"qwen:text={self.text_model}|vl={self.vision_model}"
            print(f"[adapters] QwenVLClient 已就绪: {self.backend}")
        except Exception as exc:
            self._client = None
            print(f"[adapters] OpenAI SDK 初始化失败 ({exc})，降级 Mock。")

    @staticmethod
    def _resolve_image_path(image_path: Optional[str]) -> Optional[Path]:
        if not image_path:
            return None
        path = Path(image_path)
        if not path.is_file():
            return None
        return path

    def select_model(self, image_path: Optional[str] = None) -> Tuple[str, Optional[Path]]:
        """有有效图片 -> VL 模型；否则 -> 文本模型。"""
        img = self._resolve_image_path(image_path)
        if img is not None:
            return self.vision_model, img
        return self.text_model, None

    @staticmethod
    def _image_to_data_url(path: Path) -> str:
        import base64
        import mimetypes

        mime, _ = mimetypes.guess_type(str(path))
        if mime is None:
            mime = "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _normalize_action(obj: Dict[str, Any]) -> Tuple[str, str, str]:
        direction = str(obj.get("direction", "RIGHT")).upper()
        speed = str(obj.get("speed", "SLOW_DOWN")).upper()
        reason = str(obj.get("reason", "VLM 决策"))
        if direction == "STOP" and speed == "STOP":
            direction = "STRAIGHT"  # 零速度下方向无影响；兼容模型输出的停止方向。
        if direction not in {"LEFT", "STRAIGHT", "RIGHT"}:
            direction = "RIGHT"
        if speed not in {"STOP", "SLOW_DOWN", "CONSTANT"}:
            speed = "SLOW_DOWN"
        return direction, speed, reason

    @contextmanager
    def decision_budget(self, deadline):
        """Only the current HTTP decision thread opts in. A4 remains independent."""
        info = {"attempts": 0, "retry": None, "deadline": deadline}
        self._request_context.info = info
        try:
            yield info
        finally:
            self._request_context.info = None

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Optional[str] = None,
    ) -> str:
        assert self._client is not None
        model_name, img = self.select_model(image_path)
        if self.strict_vision and image_path and img is None:
            raise FileNotFoundError(f"图片不存在: {image_path}")
        self.model = model_name

        if img is not None:
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": self._image_to_data_url(img)}},
            ]
        else:
            user_content = user_prompt

        last_err: Optional[Exception] = None
        budget = getattr(getattr(self, "_request_context", None), "info", None)
        for attempt in range(2 if budget is not None else self.max_retries + 1):
            try:
                extra = {}
                if budget is not None:
                    remaining = budget["deadline"]-time.monotonic()
                    if remaining < .25:
                        raise TimeoutError("decision deadline")
                    # SDK timeouts apply per I/O phase, not to the whole call.
                    # Leave room for a new connection on a second attempt.
                    connect_s=min(2.4,remaining*.45) if not attempt else min(1.5,remaining*.25)
                    budget_s=min(self.timeout_sec,remaining-(connect_s if attempt else .10))
                    extra["timeout"] = self._timeout_factory(budget_s,connect=connect_s)
                    budget["attempts"] += 1
                if img is not None and model_name.lower().startswith("qwen3-vl"):
                    # Qwen3-VL non-thinking JSON mode constrains output syntax.
                    extra["response_format"] = {"type": "json_object"}
                resp = self._client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.1,
                    **extra,
                )
                if budget is not None and time.monotonic()>budget["deadline"]:
                    raise TimeoutError("response beyond decision budget")
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_err = exc
                if budget is not None:
                    if attempt or not retryable_vlm_error(exc):
                        break
                    if budget["deadline"]-time.monotonic() < 1.5:
                        budget["retry"]="insufficient_budget"
                        break
                    budget["retry"]=type(exc).__name__
                    time.sleep(.5)
                    continue
                # VL 模型不存在时：丢掉图片，降级纯文本模型继续（省返工、给明确日志）
                err_text = str(exc).lower()
                if not self.strict_vision and img is not None and ("model not exist" in err_text or "does not exist" in err_text):
                    print(
                        f"[adapters] VL 模型 `{model_name}` 不可用，丢弃图像并降级到文本模型 `{self.text_model}`。"
                    )
                    model_name = self.text_model
                    self.model = model_name
                    user_content = user_prompt + "\n（注：现场图像未能送入多模态模型，仅依据文本描述符决策。）"
                    img = None
                    continue
                if attempt < self.max_retries:
                    time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Qwen API 调用失败: {last_err}") from last_err

    def decide_social_action(
        self,
        descriptor: str,
        l1_rule: str,
        l2_lesson: Optional[str],
        image_path: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        self.last_used_l2 = None
        self.last_photo_roles = {}
        self.last_maneuver = None
        if self._client is None:
            if self.strict_vision:
                raise RuntimeError("严格多模态模式需要有效的 Qwen 客户端")
            return self._fallback.decide_social_action(descriptor, l1_rule, l2_lesson, image_path)

        if "TRACK_STATE=" in descriptor:
            from ros1_nav.agent_contract import MANEUVERS
            context=json.loads(descriptor.split("TRACK_STATE=",1)[1])
            choices=context.get("allowed_actions")
            selection=(
                "仿真地图与轨迹预测两者将同时占用狭窄门洞。当前只可选 "
                "WAIT_OUTSIDE_DOOR（停在门外让对向行人先行，连续确认通行后恢复）或 HOLD（证据不足，暂不决策）。"
                "地图可行性约束优先于通用规则。"
                if choices==["WAIT_OUTSIDE_DOOR","HOLD"] else
                "KEEP_RIGHT 向右绕行，KEEP_LEFT 向左绕行，YIELD_BEHIND 等横穿者走过后从其身后通过，"
                "WAIT_OUTSIDE_DOOR 在单向门外等待对向行人通过，STOP_GESTURE 响应明确举手，"
                "PHOTO_BYPASS 双人拍照绕后，SLOW_STRAIGHT 直行减速。无把握用 HOLD。")
            raw = self._chat(
                "你是室内移动机器人的社交导航规划器。根据实拍图、地图信息和跟踪状态独立选择一个机动策略。"
                "x 向前，y 向左，速度已扣除机器人自身运动。考虑朝向、行人未来路径、通道宽度和抢行风险。"
                "人车中心距离至少0.65米。side_by_side_upper_bound_m_if_y_unchanged 是行人保持横向位置时，"
                "在最窄处并行的横向距离上界，尚未扣除车宽。先判断空间可行性，再考虑通用礼仪。"
                +("insufficient_space 中列明的方向达不到最小间距，禁止选择对应的侧绕动作。"
                  if "insufficient_space" in context else "")
                +selection+
                '只输出 JSON {"maneuver":"枚举值","reason":"15字以内","used_l2":false}。'
                "used_l2 仅在确实采用提供的教训时为 true。"
                "若历史教训含门外等待或推荐动作 STRAIGHT/STOP，优先 WAIT_OUTSIDE_DOOR。",
                descriptor+"\n通用礼仪 "+l1_rule+"\n历史教训 "+(l2_lesson or "无"),image_path=image_path)
            obj = self._extract_json_obj(raw) or {}
            name = obj.get("maneuver")
            if not isinstance(name,str) or name not in MANEUVERS:
                raise ValueError("invalid tracked maneuver")
            self.last_maneuver=name
            self.last_used_l2=bool(l2_lesson and obj.get("used_l2") is True)
            return (*MANEUVERS[name],str(obj.get("reason",""))[:200])
        system_prompt = (
            "你是社交导航决策器。只输出一个 JSON 对象，不要 Markdown。"
            '格式: {"direction":"LEFT|STRAIGHT|RIGHT","speed":"STOP|SLOW_DOWN|CONSTANT","reason":"...","used_l2":true或false,'
            '"photo_scene":"PHOTO|NOT_PHOTO|UNKNOWN","photographer_id":"PERSON_1|PERSON_2|UNKNOWN","camera_evidence":"VISIBLE|UNKNOWN"}'
            "人物编号仅对应输入中本帧给出的检测框，只有清楚看见持手机或相机拍摄才填 PHOTO 与 VISIBLE；"
            "缺少明确证据或编号无法对应时填 UNKNOWN，绝不根据位置猜测角色。"
            "used_l2 仅在本次动作明确采用提供的 L2 建议时为 true；没有 L2 时必须为 false。"
            "direction 只能为 LEFT、STRAIGHT、RIGHT 之一；停车时 direction 使用 STRAIGHT，speed 使用 STOP。"
            "若提供了现场图像，请结合图像判断行人朝向、拍照视线、通道宽窄等。"
            "速度选择：仅在看见明确停车手势、行人完全堵死通道、或必须停等的社交活动（如拍照视线走廊）时使用 STOP；"
            "距离近本身不是 STOP 理由：行人静止站立且一侧通道仍可通行时，应 SLOW_DOWN，并把 direction 指向可通行一侧绕行；"
            "图像模糊、只有墙面/地板几何、看不清行人时，禁止因不确定而 STOP，应选 SLOW_DOWN 或在确无人时 CONSTANT；"
            "迎面礼让优先 SLOW_DOWN+靠右，不要默认完全停车。"
        )
        user_prompt = (
            f"场景描述符: {descriptor}\n"
            f"L1 静态礼仪: {l1_rule}\n"
            f"L2 动态避坑: {l2_lesson or '无'}\n"
            "请给出离散社交动作。不要把「不确定」写成 STOP。"
        )
        try:
            raw = self._chat(system_prompt, user_prompt, image_path=image_path)
            obj = self._extract_json_obj(raw)
            if obj is None:
                if self.strict_vision:
                    raise ValueError("多模态模型未返回可解析的 JSON 对象")
                direction = "RIGHT"
                speed = "SLOW_DOWN"
                for d in ("LEFT", "STRAIGHT", "RIGHT"):
                    if d in raw.upper():
                        direction = d
                        break
                for s in ("STOP", "SLOW_DOWN", "CONSTANT"):
                    if s in raw.upper():
                        speed = s
                        break
                return direction, speed, raw[:120]
            from ros1_nav.photo_roles import parse_photo_roles
            self.last_photo_roles = parse_photo_roles(obj)
            direction_value = str(obj.get("direction", "")).upper()
            speed_value = str(obj.get("speed", "")).upper()
            used_l2 = obj.get("used_l2")
            self.last_used_l2 = used_l2 if isinstance(used_l2, bool) and l2_lesson else None
            if self.strict_vision and (direction_value not in {"LEFT", "STRAIGHT", "RIGHT"}
                                       and not (direction_value == "STOP" and speed_value == "STOP")
                                       or speed_value not in {"STOP", "SLOW_DOWN", "CONSTANT"}):
                raise ValueError("模型返回的动作不在允许集合中")
            return self._normalize_action(obj)
        except Exception as exc:
            if self.strict_vision:
                raise
            print(f"[adapters] Qwen 决策失败，降级 Mock: {exc}")
            return self._fallback.decide_social_action(descriptor, l1_rule, l2_lesson, image_path)

    def reflect_on_anomaly(
        self,
        descriptor: str,
        failed_action: str,
        anomaly_type: str,
        image_path: Optional[str] = None,
    ) -> str:
        if self._client is None:
            if self.strict_vision:
                raise RuntimeError("严格多模态模式需要有效的 Qwen 客户端")
            return self._fallback.reflect_on_anomaly(
                descriptor, failed_action, anomaly_type, image_path
            )
        system_prompt = (
            "你是社交导航复盘助手。只输出一个 JSON 对象："
            '{"lesson":"一句可检索的避坑经验","direction":"LEFT|STRAIGHT|RIGHT或null","speed":"STOP|SLOW_DOWN|CONSTANT或null"}'
            "只有证据足以给出明确建议动作时才填写 direction 和 speed，否则两项均为 null。"
            "若异常类型写明建议已被几何层降级为某安全机动，lesson 必须推荐该安全机动对应的 direction/speed，"
            "禁止再推荐被拦截的原建议；迎面狭窄门洞门外等待对应 STRAIGHT/STOP。"
            "若复盘提供两侧静态净距，且失败动作选择了较窄一侧，请给出下一次同拓扑下可试用的具体替代动作，"
            "条件和风险写入 lesson。若另一侧也受限，不能强行建议绕行。"
            "若提供了现场图像，请结合图像中的空间关系蒸馏经验。"
        )
        user_prompt = (
            f"场景: {descriptor}\n失败动作: {failed_action}\n异常类型: {anomaly_type}\n"
            "请蒸馏一句下次可检索的避坑经验。"
        )
        try:
            raw = self._chat(system_prompt, user_prompt, image_path=image_path)
            obj = self._extract_json_obj(raw)
            if obj and obj.get("lesson"):
                lesson = str(obj["lesson"])
                direction = str(obj.get("direction", "")).upper()
                speed = str(obj.get("speed", "")).upper()
                if direction in {"LEFT", "STRAIGHT", "RIGHT"} and speed in {"STOP", "SLOW_DOWN", "CONSTANT"}:
                    lesson += " [推荐动作:%s/%s]" % (direction, speed)
                return lesson
            cleaned = raw.strip().strip('"')
            return cleaned[:200] if cleaned else self._fallback.reflect_on_anomaly(
                descriptor, failed_action, anomaly_type, image_path
            )
        except Exception as exc:
            if self.strict_vision:
                raise
            print(f"[adapters] Qwen 反思失败，降级 Mock: {exc}")
            return self._fallback.reflect_on_anomaly(
                descriptor, failed_action, anomaly_type, image_path
            )


# ==============================================================================
# 4. JSON 持久化 + CSV 指标记录
# ==============================================================================

class MemoryPersistence:
    """语义缓存 + L2 经验 JSON 落盘 / 加载。"""

    def __init__(self, path: str | Path = "memory_store.json"):
        self.path = Path(path)

    def save(self, cache_store: FaissSemanticCacheStore, memory_store: FaissDualLayerMemoryStore,
             metadata: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "cache": cache_store.export_state(),
            "l2_lessons": memory_store.export_l2(),
            "metadata": metadata or {},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, cache_store: FaissSemanticCacheStore, memory_store: FaissDualLayerMemoryStore,
             allow_simulated: bool = False) -> bool:
        if not self.path.exists():
            return False
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("metadata", {}).get("simulated_execution") and not allow_simulated:
            raise ValueError("拒绝载入模拟遥测验真的缓存；测试时可显式允许模拟数据。")
        cache_store.import_state(payload.get("cache", {}))
        memory_store.import_l2(payload.get("l2_lessons", []))
        return True


class DecisionCsvLogger:
    """记录每次决策的耗时、命中状态、异常类型，供论文曲线使用。"""

    FIELDNAMES = [
        "timestamp",
        "descriptor",
        "hit_miss",
        "max_sim",
        "action_source",
        "direction",
        "speed",
        "total_ms",
        "is_anomaly",
        "anomaly_type",
        "cache_size",
        "l2_count",
    ]

    def __init__(self, path: str | Path = "decision_metrics.csv"):
        self.path = Path(path)
        self._lock = threading.Lock()
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.FIELDNAMES).writeheader()

    def log(self, row: Dict[str, Any]) -> None:
        with self._lock:
            with self.path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writerow({k: row.get(k, "") for k in self.FIELDNAMES})


# ==============================================================================
# 5. 装配真实组件的系统工厂
# ==============================================================================

class RealSocialNavSystem(SocialNavMultiAgentSystem):
    """使用 adapters 中层插件装配的多智能体系统，兼容原 step()/close()。"""

    def __init__(
        self,
        hit_threshold: float = 0.90,
        memory_path: str = "memory_store.json",
        csv_path: str = "decision_metrics.csv",
        auto_load_memory: bool = True,
        auto_save_memory: bool = True,
        prefer_bge: bool = True,
        min_clip_margin: Optional[float] = 0.02,
    ):
        # 故意不调用父类 __init__，避免装入 Mock 默认件
        self.embedder = BgeFaissEmbedder() if prefer_bge else LocalTopologyDenseEmbedder()
        self.vlm_client = QwenVLClient(fallback_latency_sec=0.08, strict_vision=True)
        dim = getattr(self.embedder, "dim", 384)
        self.cache_store = FaissSemanticCacheStore(self.embedder, hit_threshold=hit_threshold, dim=dim,
                                                   require_same_activity=True)
        self.memory_store = FaissDualLayerMemoryStore(self.embedder, dim=dim)

        self.a1_router = PerceptionRouterAgent(self.embedder, self.cache_store, min_clip_margin=min_clip_margin)
        self.a2_decision = SocialDecisionAgent(self.memory_store, self.vlm_client)
        self.a3_monitor = ExecutionMonitorAgent()
        self.a4_reflection = AsyncReflectionAgent(self.cache_store, self.memory_store, self.vlm_client)

        self.persistence = MemoryPersistence(memory_path)
        self.csv_logger = DecisionCsvLogger(csv_path)
        self.auto_save_memory = auto_save_memory
        if auto_load_memory:
            loaded = self.persistence.load(self.cache_store, self.memory_store)
            if loaded:
                print(f"[adapters] 已从 {memory_path} 恢复记忆 (cache={self.cache_store.size()}, L2={self.memory_store.l2_count()})")

    def log_cycle(
        self,
        descriptor: str,
        hit_entry: Any,
        max_sim: float,
        action: SocialAction,
        total_ms: float,
        feedback: Any,
    ) -> None:
        self.csv_logger.log(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "descriptor": descriptor,
                "hit_miss": "HIT" if hit_entry is not None else "MISS",
                "max_sim": f"{max_sim:.4f}",
                "action_source": action.source,
                "direction": action.direction,
                "speed": action.speed,
                "total_ms": f"{total_ms:.2f}",
                "is_anomaly": feedback.is_anomaly,
                "anomaly_type": feedback.anomaly_type or "",
                "cache_size": self.cache_store.size(),
                "l2_count": self.memory_store.l2_count(),
            }
        )
        if self.auto_save_memory:
            self.persistence.save(self.cache_store, self.memory_store)

    def close(self) -> None:
        if self.auto_save_memory:
            self.persistence.save(self.cache_store, self.memory_store)
        super().close()


def calibrate_hit_threshold(embedder: Optional[BaseEmbedder] = None) -> Dict[str, Any]:
    """
    标定同拓扑 / 拓扑突变相似度，辅助选择 θ_hit。

    注意: local_dense 下常见建议约 0.84；真实 bge-small-zh-v1.5 的相似度分布更紧、偏高，
    拓扑突变分界往往落在 0.90~0.94，装上 sentence-transformers 后必须重跑本函数。
    """
    emb = embedder or BgeFaissEmbedder()
    same_a = emb.encode("社交活动:双人拍照 | 布局:摄影师在左,被拍者在右,间距3.0m | 物理拓扑:摄影师背后空旷")
    same_b = emb.encode("社交活动:双人拍照 | 布局:摄影师在左,被拍者在右,间距2.7m | 物理拓扑:摄影师背后空旷")
    wall = emb.encode("社交活动:双人拍照 | 布局:摄影师在左,被拍者在右,间距2.5m | 物理拓扑:摄影师背后受阻(紧贴墙壁)")
    sim_same = emb.cosine_similarity(same_a, same_b)
    sim_wall = emb.cosine_similarity(same_a, wall)
    gap = sim_same - sim_wall
    # 仅为两对样本的试验阈值：不应截断到 0.95，否则可能落在负样本之下。
    suggested = round((sim_same + sim_wall) / 2.0, 4) if gap > 0 else None
    backend = getattr(emb, "backend", "unknown")
    needs_bge_recal = not str(backend).startswith("bge:")
    return {
        "backend": backend,
        "sim_same_topology": sim_same,
        "sim_topology_change": sim_wall,
        "similarity_gap": gap,
        "suggested_theta_hit": suggested,
        "needs_bge_recalibration": needs_bge_recal,
        "bge_note": (
            "当前不是真实 BGE：θ_hit≈0.84 仅对 local_dense 有效。"
            "安装 sentence-transformers 启用 bge-small-zh-v1.5 后务必重标定；"
            "BGE 下不相关句也可能 0.65~0.75，同场景拓扑差常见 0.85~0.90，分界多在 0.90~0.94。"
            if needs_bge_recal
            else "已使用真实 BGE，请以本次 suggested_theta_hit 更新 hit_threshold。"
        ),
    }


if __name__ == "__main__":
    stats = calibrate_hit_threshold()
    print("θ_hit 标定结果:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
