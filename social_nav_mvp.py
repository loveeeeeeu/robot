# -*- coding: utf-8 -*-
"""
================================================================================
第 3 章最小可运行原型 (MVP):
《基于动态规范检索与记忆自进化的实时社交导航多智能体框架》

核心架构闭环:
  A1 (PerceptionRouterAgent)   : 生成结构化场景描述符 -> 向量检索语义缓存 -> 快/慢路由
  A2 (SocialDecisionAgent)     : Dynamic RAG (L1静态礼仪 + L2动态避坑) + VLM 慢通道推理
  A3 (ExecutionMonitorAgent)   : 离散动作映射 (v_h, w_h) + 物理异常监测 (急刹/近距/冻结)
  A4 (AsyncReflectionAgent)    : 后台异步线程消费反馈 -> 验真回填 / 淘汰错误缓存 / 蒸馏 L2 经验

运行方式:
  直接运行 `python social_nav_mvp.py` (零第三方依赖，标准库开箱即跑)
  后续接入实机时，只需替换 BaseEmbedder / BaseVLMClient / ROS 接口即可平滑升级。
================================================================================
"""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. 核心数据结构定义 (Data Models)
# ==============================================================================

@dataclass
class SensorSnapshot:
    """模拟多模态传感器输入 (YOLOv8 + RealSense D435i + Livox Mid-360)"""
    activity_tag: str          # 轻量 CLIP 分类得到的社交活动标签 (如: 双人拍照, 狭窄门洞迎面)
    layout_desc: str           # YOLO + 深度图提取的人员布局与距离
    topology_desc: str         # 激光雷达扇区提取的物理拓扑 (如: 摄影师背后空旷 / 背后受阻贴墙)
    ego_state: str = "直行, 0.35m/s"
    image_ref: str = "frame_rgb.jpg"
    clip_margin: Optional[float] = None  # Top-1/Top-2 原始余弦差值，不是概率
    person_count: Optional[int] = None  # 检测器报告的人数；None 表示不可用


@dataclass
class SocialAction:
    """离散社交动作原语 (兼容 VLM-Social-Nav 接口)"""
    direction: str             # LEFT / STRAIGHT / RIGHT
    speed: str                 # STOP / SLOW_DOWN / CONSTANT
    target_v: float            # 映射后的期望线速度 v_h (m/s)
    target_w: float            # 映射后的期望角速度 w_h (rad/s)
    source: str                # FAST_CACHE 或 SLOW_VLM_RAG
    reason: str = ""
    used_l2: Optional[bool] = None  # model self-report, not proof of causal influence
    photo_scene: Optional[str] = None
    photographer_index: Optional[int] = None
    maneuver: Optional[str] = None

    def label(self) -> str:
        return f"Move {self.direction} with {self.speed}"


@dataclass
class CacheEntry:
    """高频语义缓存条目 (Semantic Cache Item)"""
    entry_id: str
    descriptor: str
    vector: Dict[str, float]
    action: SocialAction
    verified_count: int = 1
    created_at: float = field(default_factory=time.time)


@dataclass
class MemoryRule:
    """双层自进化记忆库条目 (L1 静态礼仪 / L2 动态避坑经验)"""
    rule_id: str
    layer: str                 # "L1_STATIC" 或 "L2_DYNAMIC"
    scene_key: str
    content: str
    vector: Dict[str, float]
    status: str = "VERIFIED"   # L2 新经验默认 CANDIDATE，验真后再晋升


@dataclass
class TelemetrySample:
    """A3 底层 20Hz 物理遥测快照 (来自 /odom, /cmd_vel, /scan)"""
    v_prev: float              # 上一时刻线速度 (m/s)
    v_curr: float              # 当前线速度 (m/s)
    dt: float                  # 时间步长 (s)
    min_human_dist: float      # 与行人的最小距离 (m)
    zero_vel_duration: float   # 低速停滞持续时长 (s)
    reached_goal: bool = False


@dataclass
class ExecutionFeedback:
    """A3 发送给 A4 的执行反馈包 (验真或异常快照)"""
    descriptor: str
    vector: Dict[str, float]
    action: SocialAction
    is_anomaly: bool
    anomaly_type: Optional[str] = None     # Sudden_Braking / Proxemics_Violation / Freezing_Deadlock
    cache_entry_id: Optional[str] = None   # 若动作来自缓存，记录 ID 以便出错时淘汰
    image_ref: Optional[str] = "frame_rgb.jpg"
    cacheable: bool = True


# ==============================================================================
# 2. 轻量向量化器与 VLM 接口抽象 (便于后续无缝替换真实模型)
# ==============================================================================

class BaseEmbedder:
    """文本嵌入基类：后续可替换为 SentenceTransformer('BAAI/bge-small-zh-v1.5')"""
    def encode(self, text: str) -> Dict[str, float]:
        raise NotImplementedError

    @staticmethod
    def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        common_keys = set(vec_a.keys()) & set(vec_b.keys())
        dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)


class LightweightDescriptorEmbedder(BaseEmbedder):
    """
    零依赖轻量语义编码器 (MVP 演示用):
    对结构化场景描述符按字符 2-gram 与字段关键词加权编码，
    对核心字段（社交活动、物理拓扑）赋予更高权重，使拓扑突变时相似度显著下降。
    """
    def encode(self, text: str) -> Dict[str, float]:
        cleaned = re.sub(r"\s+", "", text)
        counts: Counter = Counter()

        # 1. 字符 2-gram 特征
        for i in range(len(cleaned) - 1):
            gram = cleaned[i:i + 2]
            counts[gram] += 1.0

        # 2. 针对结构化字段中的“物理拓扑”和“社交活动”加权，模拟强语义区分度
        segments = text.split("|")
        for seg in segments:
            seg_clean = re.sub(r"\s+", "", seg)
            if "物理拓扑:" in seg_clean:
                val = seg_clean.split("物理拓扑:")[-1]
                for i in range(len(val) - 1):
                    counts[f"TOPO_{val[i:i+2]}"] += 3.0
            elif "社交活动:" in seg_clean:
                val = seg_clean.split("社交活动:")[-1]
                for i in range(len(val) - 1):
                    counts[f"ACT_{val[i:i+2]}"] += 2.5

        return dict(counts)


class BaseVLMClient:
    """多模态大模型客户端基类：后续可替换为 OpenAI SDK 调用 Qwen-VL / GPT-4V"""
    def decide_social_action(
        self,
        descriptor: str,
        l1_rule: str,
        l2_lesson: Optional[str],
        image_path: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        raise NotImplementedError

    def reflect_on_anomaly(
        self,
        descriptor: str,
        failed_action: str,
        anomaly_type: str,
        image_path: Optional[str] = None,
    ) -> str:
        raise NotImplementedError


class MockVLMClient(BaseVLMClient):
    """
    模拟 VLM 客户端 (模拟真实大模型推理延迟与推理逻辑):
    方便在无 API Key 情况下完整跑通第 3 章的 RAG、缓存与异步反思进化闭环。
    """
    def __init__(self, simulated_latency_sec: float = 0.6):
        # 演示时用 0.6s 代表真实环境中 2.0~3.0s 的慢通道推理延迟
        self.simulated_latency_sec = simulated_latency_sec

    def decide_social_action(
        self,
        descriptor: str,
        l1_rule: str,
        l2_lesson: Optional[str],
        image_path: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        del image_path  # Mock 仅依据文本描述符
        time.sleep(self.simulated_latency_sec)

        # 场景 1: 双人拍照
        if "双人拍照" in descriptor:
            if "受阻" in descriptor or "贴墙" in descriptor:
                return (
                    "STRAIGHT",
                    "STOP",
                    "摄影师紧贴墙壁无法从后方绕行，且严禁穿越镜头，故原地礼貌停等。",
                )
            return (
                "LEFT",
                "SLOW_DOWN",
                "摄影师在左且背后空旷，遵循 L1 规范从摄影师背后减速绕行，避免闯入镜头。",
            )

        # 场景 2: 狭窄门洞迎面相遇
        if "狭窄门洞" in descriptor:
            # 关键进化点：如果检索到了 L2 动态避坑经验，决策发生质变！
            if l2_lesson and ("停车" in l2_lesson or "STOP" in l2_lesson):
                return (
                    "RIGHT",
                    "STOP",
                    f"命中 L2 动态避坑经验 ({l2_lesson})，提前在门外靠右完全停车让行。",
                )
            return (
                "RIGHT",
                "SLOW_DOWN",
                "仅依据 L1 通用靠右规范，尝试靠右减速通过门洞。",
            )

        # 默认安全礼让
        return ("RIGHT", "SLOW_DOWN", "遵循常规靠右礼让规范减速通过。")

    def reflect_on_anomaly(
        self,
        descriptor: str,
        failed_action: str,
        anomaly_type: str,
        image_path: Optional[str] = None,
    ) -> str:
        del image_path
        time.sleep(0.3)
        if "狭窄门洞" in descriptor and anomaly_type == "Freezing_Deadlock":
            return "狭窄门洞遇迎面行人时靠右减速易死锁，须提前在门外靠右执行STOP完全让行。"
        if anomaly_type.startswith("Infeasible_Proposal") and "WAIT_OUTSIDE_DOOR" in anomaly_type:
            return "狭窄门洞迎面占用重叠时不可侧绕或身后通过，须提前 WAIT_OUTSIDE_DOOR [推荐动作:STRAIGHT/STOP]"
        if anomaly_type == "Proxemics_Violation":
            return "该地形通道受限，切勿贴近行人强行绕行，应提前减速并拉大横向距离。"
        return f"针对[{descriptor[:18]}]执行[{failed_action}]触发{anomaly_type}，下次需提前降速礼让。"


# ==============================================================================
# 3. 共享存储层: 高频语义缓存库 + 双层自进化记忆库 (线程安全)
# ==============================================================================

class SemanticCacheStore:
    """高频语义缓存库 (Semantic Cache，后续可无缝替换为 FAISS IndexFlatIP)"""
    def __init__(self, embedder: BaseEmbedder, hit_threshold: float = 0.90):
        self.embedder = embedder
        self.hit_threshold = hit_threshold
        self._entries: Dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self._counter = 0

    def query(self, query_vec: Dict[str, float]) -> Tuple[Optional[CacheEntry], float]:
        with self._lock:
            best_entry: Optional[CacheEntry] = None
            best_sim = 0.0
            for entry in self._entries.values():
                sim = self.embedder.cosine_similarity(query_vec, entry.vector)
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry
            if best_entry is not None and best_sim >= self.hit_threshold:
                return best_entry, best_sim
            return None, best_sim

    def upsert_verified(self, descriptor: str, vec: Dict[str, float], action: SocialAction) -> str:
        with self._lock:
            # 若已存在极度相似条目则增加验真计数，否则新增
            for eid, entry in self._entries.items():
                if self.embedder.cosine_similarity(vec, entry.vector) >= 0.98:
                    entry.verified_count += 1
                    entry.action = action
                    return eid
            self._counter += 1
            eid = f"CACHE_{self._counter:03d}"
            cached_action = SocialAction(
                direction=action.direction,
                speed=action.speed,
                target_v=action.target_v,
                target_w=action.target_w,
                source="FAST_CACHE",
                reason=f"复用已验证经验 [{eid}]",
            )
            self._entries[eid] = CacheEntry(
                entry_id=eid,
                descriptor=descriptor,
                vector=vec,
                action=cached_action,
            )
            return eid

    def evict(self, entry_id: str) -> bool:
        with self._lock:
            if entry_id in self._entries:
                del self._entries[entry_id]
                return True
            return False

    def size(self) -> int:
        with self._lock:
            return len(self._entries)


class DualLayerMemoryStore:
    """双层自进化记忆库: L1 静态通用社交礼仪库 + L2 动态情景避坑经验库"""
    def __init__(self, embedder: BaseEmbedder):
        self.embedder = embedder
        self._l1_rules: List[MemoryRule] = []
        self._l2_lessons: List[MemoryRule] = []
        self._lock = threading.Lock()
        self._init_default_l1_norms()

    def _init_default_l1_norms(self) -> None:
        """预置 L1 静态通用社交礼仪"""
        default_norms = [
            ("L1_01", "社交活动:双人拍照", "严禁穿越摄影师与被拍者之间的视线走廊，优先从摄影师后方绕行；若后方受阻则原地停等。"),
            ("L1_02", "社交活动:狭窄门洞迎面", "走廊或门洞遇迎面行人遵循靠右通行规范，主动减速礼让。"),
            ("L1_03", "社交活动:十字路口交汇", "十字路口遇横向穿行行人应礼貌减速，优先从行人身后绕行而非身前切入。"),
            ("L1_04", "社交活动:行人举手停止", "检测到行人举手示意停止时，立即执行原地制动并等待放行信号。"),
            ("L1_05", "社交活动:走廊单人迎面", "走廊中静止站立、未示意停止的行人：保持社交距离，减速并从通道较宽一侧绕行，不要仅因距离近而原地停车。"),
        ]
        for rid, key, content in default_norms:
            self._l1_rules.append(
                MemoryRule(
                    rule_id=rid,
                    layer="L1_STATIC",
                    scene_key=key,
                    content=content,
                    vector=self.embedder.encode(key + " " + content),
                )
            )

    def retrieve_top1_each(
        self, query_vec: Dict[str, float], l2_threshold: float = 0.45
    ) -> Tuple[Optional[MemoryRule], Optional[MemoryRule]]:
        """双层联合检索: 同时取 Top-1 L1 静态礼仪 + Top-1 L2 动态避坑经验"""
        with self._lock:
            best_l1 = max(
                self._l1_rules,
                key=lambda r: self.embedder.cosine_similarity(query_vec, r.vector),
                default=None,
            )
            best_l2: Optional[MemoryRule] = None
            best_l2_sim = 0.0
            for lesson in self._l2_lessons:
                if getattr(lesson, "status", "VERIFIED") == "REJECTED":
                    continue
                sim = self.embedder.cosine_similarity(query_vec, lesson.vector)
                if sim > best_l2_sim:
                    best_l2_sim = sim
                    best_l2 = lesson
            if best_l2_sim < l2_threshold:
                best_l2 = None
            return best_l1, best_l2

    def add_l2_lesson(self, scene_descriptor: str, lesson_content: str) -> str:
        with self._lock:
            rid = f"L2_{len(self._l2_lessons) + 1:02d}"
            self._l2_lessons.append(
                MemoryRule(
                    rule_id=rid,
                    layer="L2_DYNAMIC",
                    scene_key=scene_descriptor,
                    content=lesson_content,
                    vector=self.embedder.encode(scene_descriptor + " " + lesson_content),
                )
            )
            return rid

    def l2_count(self) -> int:
        with self._lock:
            return len(self._l2_lessons)


# ==============================================================================
# 4. 四大核心协同智能体 (A1 / A2 / A3 / A4)
# ==============================================================================

def map_discrete_action_to_velocity(direction: str, speed: str, v_curr: float = 0.35) -> Tuple[float, float]:
    """将离散社交动作映射为 DWA 期望速度 (v_h, w_h)，兼容 VLM-Social-Nav"""
    speed_map = {
        "STOP": 0.0,
        "SLOW_DOWN": max(0.15, v_curr - 0.15),
        "CONSTANT": v_curr,
    }
    dir_map = {
        "LEFT": 0.45,
        "STRAIGHT": 0.0,
        "RIGHT": -0.45,
    }
    return speed_map.get(speed, 0.2), dir_map.get(direction, 0.0)


class PerceptionRouterAgent:
    """A1: 感知与语义路由代理 (零重型 VLM，本地毫秒级完成填表与缓存路由)"""
    def __init__(self, embedder: BaseEmbedder, cache_store: SemanticCacheStore,
                 min_clip_margin: Optional[float] = None):
        self.embedder = embedder
        self.cache_store = cache_store
        if min_clip_margin is not None and (not math.isfinite(min_clip_margin) or min_clip_margin < 0):
            raise ValueError("min_clip_margin 必须为有限非负数")
        self.min_clip_margin = min_clip_margin

    def cache_gate_reason(self, snap: SensorSnapshot) -> Optional[str]:
        # 冲突检查使用未经掩码的原始 CLIP 结果；YOLO 未检出不等于现场无人。
        if snap.person_count is not None and snap.person_count >= 0:
            if snap.person_count >= 1 and snap.activity_tag == "空走廊":
                return "detector_conflict_person_vs_empty"
            if snap.person_count == 0 and snap.activity_tag in {"双人拍照空旷", "双人拍照贴墙"}:
                return "detector_conflict_no_person_vs_two_person_photo"
        if self.min_clip_margin is None:
            return None
        if snap.clip_margin is None or not math.isfinite(snap.clip_margin) or snap.clip_margin < 0:
            return "clip_margin_missing_or_invalid"
        if snap.clip_margin < self.min_clip_margin:
            return "clip_margin_below_threshold"
        return None

    def build_descriptor(self, snap: SensorSnapshot) -> str:
        return (
            f"社交活动:{snap.activity_tag} | "
            f"布局:{snap.layout_desc} | "
            f"物理拓扑:{snap.topology_desc}"
        )

    def perceive_and_route(
        self, snap: SensorSnapshot, *, geometry_verified=False
    ) -> Tuple[str, Dict[str, float], Optional[CacheEntry], float, float]:
        t0 = time.perf_counter()
        descriptor = self.build_descriptor(snap)
        vec = self.embedder.encode(descriptor)
        hit_entry, max_sim = self.cache_store.query(vec)
        accept_descriptor = getattr(self.cache_store, "accept_descriptor", None)
        if hit_entry is not None and accept_descriptor and not accept_descriptor(descriptor, hit_entry):
            hit_entry = None
        gate=self.cache_gate_reason(snap)
        if gate is not None and not (geometry_verified and gate=="clip_margin_below_threshold"):
            hit_entry = None
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return descriptor, vec, hit_entry, max_sim, latency_ms


class SocialDecisionAgent:
    """A2: 社交决策代理 (Dynamic RAG + VLM 慢通道)"""
    def __init__(self, memory_store: DualLayerMemoryStore, vlm_client: BaseVLMClient):
        self.memory_store = memory_store
        self.vlm_client = vlm_client

    def decide(
        self,
        descriptor: str,
        query_vec: Dict[str, float],
        image_path: Optional[str] = None,
        *, lesson_scene=None,
    ) -> Tuple[SocialAction, Optional[MemoryRule], Optional[MemoryRule], float]:
        t0 = time.perf_counter()
        kwargs = {} if lesson_scene is None else {"scene": lesson_scene}
        l1_rule, l2_lesson = self.memory_store.retrieve_top1_each(query_vec, **kwargs)
        l1_text = l1_rule.content if l1_rule else "保持安全礼貌通行。"
        l2_text = l2_lesson.content if l2_lesson else None
        if l2_text and getattr(l2_lesson, "status", "VERIFIED") == "CANDIDATE":
            l2_text = "（待验证经验，仅供参考；与现场图像冲突时以图像为准）" + l2_text

        direction, speed, reason = self.vlm_client.decide_social_action(
            descriptor=descriptor,
            l1_rule=l1_text,
            l2_lesson=l2_text,
            image_path=image_path,
        )
        v_h, w_h = map_discrete_action_to_velocity(direction, speed)
        action = SocialAction(
            direction=direction,
            speed=speed,
            target_v=v_h,
            target_w=w_h,
            source="SLOW_VLM_RAG",
            reason=reason,
            used_l2=getattr(self.vlm_client, "last_used_l2", None),
            photo_scene=getattr(self.vlm_client, "last_photo_roles", {}).get("scene"),
            photographer_index=getattr(self.vlm_client, "last_photo_roles", {}).get("photographer_index"),
            maneuver=getattr(self.vlm_client, "last_maneuver", None),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return action, l1_rule, l2_lesson, latency_ms


class ExecutionMonitorAgent:
    """A3: 底层执行与物理监控代理 (20Hz ROS DWA 包装 + 零大模型物理异常裁判)"""
    def __init__(
        self,
        brake_accel_thresh: float = -0.8,
        proxemics_crit_dist: float = 0.55,
        freeze_vel_thresh: float = 0.05,
        freeze_time_thresh: float = 3.0,
    ):
        self.brake_accel_thresh = brake_accel_thresh
        self.proxemics_crit_dist = proxemics_crit_dist
        self.freeze_vel_thresh = freeze_vel_thresh
        self.freeze_time_thresh = freeze_time_thresh

    def execute_and_monitor(
        self,
        descriptor: str,
        vec: Dict[str, float],
        action: SocialAction,
        telemetry: TelemetrySample,
        cache_entry_id: Optional[str] = None,
        image_ref: str = "frame_rgb.jpg",
    ) -> ExecutionFeedback:
        """
        执行动作并依据物理传感器遥测自动裁判是否触发异常:
          1. 急刹 (Sudden_Braking)
          2. 近距侵入 (Proxemics_Violation)
          3. 冻结死锁 (Freezing_Deadlock，自动排除主动 STOP 礼让)
        """
        accel = (telemetry.v_curr - telemetry.v_prev) / max(telemetry.dt, 1e-3)
        anomaly_type: Optional[str] = None

        if telemetry.min_human_dist < self.proxemics_crit_dist:
            anomaly_type = "Proxemics_Violation"
        elif accel < self.brake_accel_thresh:
            anomaly_type = "Sudden_Braking"
        elif (
            not telemetry.reached_goal
            and action.speed != "STOP"
            and abs(telemetry.v_curr) < self.freeze_vel_thresh
            and telemetry.zero_vel_duration >= self.freeze_time_thresh
        ):
            anomaly_type = "Freezing_Deadlock"

        return ExecutionFeedback(
            descriptor=descriptor,
            vector=vec,
            action=action,
            is_anomaly=(anomaly_type is not None),
            anomaly_type=anomaly_type,
            cache_entry_id=cache_entry_id,
            image_ref=image_ref,
        )


class AsyncReflectionAgent:
    """A4: 异步反思进化代理 (独立后台线程运行，绝不阻塞前台 20Hz 控制与路由)"""
    def __init__(
        self,
        cache_store: SemanticCacheStore,
        memory_store: DualLayerMemoryStore,
        vlm_client: BaseVLMClient,
    ):
        self.cache_store = cache_store
        self.memory_store = memory_store
        self.vlm_client = vlm_client
        self._queue: queue.Queue[Optional[ExecutionFeedback]] = queue.Queue()
        self.errors: List[str] = []
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._running = True
        self._worker.start()

    def submit_feedback(self, feedback: ExecutionFeedback) -> None:
        """非阻塞投递执行反馈"""
        self._queue.put(feedback)

    def wait_until_idle(self) -> None:
        """等待后台异步任务处理完成 (仅用于测试/脚本同步)"""
        self._queue.join()

    def shutdown(self) -> None:
        self._running = False
        self._queue.put(None)
        self._worker.join(timeout=2.0)

    def _run_loop(self) -> None:
        while self._running:
            feedback = self._queue.get()
            if feedback is None:
                self._queue.task_done()
                break
            try:
                self._process_feedback(feedback)
            except Exception as exc:
                self.errors.append(str(exc))
                print(f"  [A4 异步反思异常] {exc}")
            finally:
                self._queue.task_done()

    def _process_feedback(self, fb: ExecutionFeedback) -> None:
        if not fb.is_anomaly:
            # 路径 A: 执行零异常 -> 验真回填语义缓存
            if fb.action.source == "SLOW_VLM_RAG" and fb.cacheable:
                eid = self.cache_store.upsert_verified(fb.descriptor, fb.vector, fb.action)
                print(f"  [A4 后台进化] ✅ 物理执行零异常，已盖章 Verified 回填语义缓存 -> {eid}")
            elif fb.action.source != "SLOW_VLM_RAG":
                print(f"  [A4 后台进化] ✅ 快通道缓存 [{fb.cache_entry_id}] 再次验真成功，置信度 +1")
            else:
                print("  [A4 后台进化] 不确定场景不回填语义缓存。")
        else:
            # 路径 B: 触发物理异常 -> 淘汰错误缓存 + 蒸馏避坑经验写入 L2 库
            print(f"  [A4 后台进化] ⚠️ 捕获异常 [{fb.anomaly_type}]，启动后台异步复盘...")
            if fb.cache_entry_id:
                evicted = self.cache_store.evict(fb.cache_entry_id)
                if evicted:
                    print(f"  [A4 后台进化] 🗑️ 已从语义缓存淘汰失效条目: {fb.cache_entry_id}")
            lesson = self.vlm_client.reflect_on_anomaly(
                descriptor=fb.descriptor,
                failed_action=fb.action.label(),
                anomaly_type=fb.anomaly_type or "Unknown",
                image_path=fb.image_ref,
            )
            anomaly=fb.anomaly_type or ""
            if anomaly.startswith("Infeasible_Proposal"):
                import re
                from ros1_nav.agent_contract import MANEUVERS
                match=re.search(r"降级为([A-Z_]+)",anomaly)
                if match and match.group(1) in MANEUVERS:
                    direction,speed=MANEUVERS[match.group(1)]
                    lesson=re.sub(r"\s*\[推荐动作:[^\]]+\]","",str(lesson)).rstrip()
                    lesson="%s [推荐动作:%s/%s]"%(lesson,direction,speed)
            if not fb.cacheable:
                print("  [A4 后台进化] 场景标签不确定，反思结果不写入可检索 L2。")
                return
            rid = self.memory_store.add_l2_lesson(fb.descriptor, lesson)
            print(f"  [A4 后台进化] 🧠 蒸馏新避坑经验写入 L2 动态库 [{rid}]: \"{lesson}\"")


# ==============================================================================
# 5. 多智能体总控协调器 (System Orchestrator)
# ==============================================================================

class SocialNavMultiAgentSystem:
    """整合 A1 + A2 + A3 + A4 的完整闭环协调器"""
    def __init__(self, hit_threshold: float = 0.90):
        self.embedder = LightweightDescriptorEmbedder()
        self.vlm_client = MockVLMClient(simulated_latency_sec=0.6)
        self.cache_store = SemanticCacheStore(self.embedder, hit_threshold=hit_threshold)
        self.memory_store = DualLayerMemoryStore(self.embedder)

        self.a1_router = PerceptionRouterAgent(self.embedder, self.cache_store)
        self.a2_decision = SocialDecisionAgent(self.memory_store, self.vlm_client)
        self.a3_monitor = ExecutionMonitorAgent()
        self.a4_reflection = AsyncReflectionAgent(self.cache_store, self.memory_store, self.vlm_client)

    def step(self, title: str, snap: SensorSnapshot, sim_telemetry: TelemetrySample) -> None:
        print(f"\n{'=' * 78}")
        print(f"▶ {title}")
        print(f"{'-' * 78}")

        # 1. A1 感知与语义路由
        descriptor, vec, hit_entry, max_sim, a1_ms = self.a1_router.perceive_and_route(snap)
        gate_reason = self.a1_router.cache_gate_reason(snap)
        print(f"  [A1 感知路由] 描述符: {descriptor}")
        print(f"  [A1 感知路由] 最高缓存相似度: {max_sim:.3f} (阈值 {self.cache_store.hit_threshold:.2f}) | 耗时: {a1_ms:.2f} ms")

        cache_id: Optional[str] = None
        if hit_entry is not None:
            # 快通道命中
            action = hit_entry.action
            cache_id = hit_entry.entry_id
            total_ms = a1_ms
            print(f"  [⚡ 快通道 HIT] 瞬间命中 {cache_id} -> {action.label()} | 总决策耗时: {total_ms:.2f} ms")
        else:
            # 慢通道: A2 Dynamic RAG + VLM
            print("  [🐢 慢通道 MISS] 路由至 A2 (Dynamic RAG + VLM) 进行深度常识推理...")
            if gate_reason and (not snap.image_ref or not Path(snap.image_ref).is_file()):
                raise FileNotFoundError("低置信度慢通道需要可读取的原图")
            decision_descriptor = descriptor
            if gate_reason:
                decision_descriptor += f" | 注意:A1活动标签不确定或检测器冲突({gate_reason})，请优先根据图片判断，勿把标签当作事实。"
            action, l1_rule, l2_lesson, a2_ms = self.a2_decision.decide(
                decision_descriptor, vec, image_path=snap.image_ref
            )
            total_ms = a1_ms + a2_ms
            print(f"  [A2 动态RAG]  L1 静态礼仪: {l1_rule.rule_id if l1_rule else 'None'}")
            print(f"  [A2 动态RAG]  L2 动态经验: {l2_lesson.rule_id + ' -> ' + l2_lesson.content if l2_lesson else '无匹配 (尚未沉淀)'}")
            print(f"  [A2 VLM决策]  输出: {action.label()} (v_h={action.target_v:.2f}, w_h={action.target_w:.2f}) | 总决策耗时: {total_ms:.1f} ms")
            print(f"  [A2 推理依据] {action.reason}")

        # 2. A3 执行与物理异常监控
        feedback = self.a3_monitor.execute_and_monitor(
            descriptor=descriptor,
            vec=vec,
            action=action,
            telemetry=sim_telemetry,
            cache_entry_id=cache_id,
            image_ref=snap.image_ref,
        )
        feedback.cacheable = gate_reason is None
        status_str = f"❌ 触发异常 ({feedback.anomaly_type})" if feedback.is_anomaly else "✅ 物理执行平稳零异常"
        print(f"  [A3 物理监控] {status_str}")

        # 3. A4 异步反思进化 (非阻塞投递，演示中 wait_until_idle 便于清晰查看日志)
        self.a4_reflection.submit_feedback(feedback)
        self.a4_reflection.wait_until_idle()

    def close(self) -> None:
        self.a4_reflection.shutdown()


# ==============================================================================
# 6. 端到端两大核心场景演示脚本 (验证提速、安全 Miss 与无微调自进化)
# ==============================================================================

def run_mvp_demo() -> None:
    system = SocialNavMultiAgentSystem(hit_threshold=0.90)

    try:
        print("\n" + "#" * 78)
        print("# 实验演练一：大厅“两人隔空拍照”三幕剧 (验证语义缓存提速 + 拓扑突变安全 Miss)")
        print("#" * 78)

        # 遭遇 1: 冷启动，摄影师背后空旷
        system.step(
            title="遭遇 1 (教学楼大厅 · 首次冷启动)",
            snap=SensorSnapshot(
                activity_tag="双人拍照",
                layout_desc="摄影师在左,被拍者在右,间距3.0m",
                topology_desc="摄影师背后空旷",
            ),
            sim_telemetry=TelemetrySample(v_prev=0.35, v_curr=0.22, dt=0.5, min_human_dist=1.2, zero_vel_duration=0.0),
        )

        # 遭遇 2: 换人换展厅，间距微变，背后仍空旷 -> 预期 Cache Hit 毫秒级提速！
        system.step(
            title="遭遇 2 (展厅走廊 · 陌生访客拍照 -> 预期快通道瞬间命中)",
            snap=SensorSnapshot(
                activity_tag="双人拍照",
                layout_desc="摄影师在左,被拍者在右,间距2.7m",
                topology_desc="摄影师背后空旷",
            ),
            sim_telemetry=TelemetrySample(v_prev=0.35, v_curr=0.22, dt=0.5, min_human_dist=1.1, zero_vel_duration=0.0),
        )

        # 遭遇 3: 窄走廊摄影师紧贴墙壁 -> 预期安全 Miss，自动唤醒 VLM 原地停等！
        system.step(
            title="遭遇 3 (窄走廊 · 摄影师背后紧贴墙壁 -> 预期安全 Miss 切回慢通道)",
            snap=SensorSnapshot(
                activity_tag="双人拍照",
                layout_desc="摄影师在左,被拍者在右,间距2.5m",
                topology_desc="摄影师背后受阻(紧贴墙壁)",
            ),
            sim_telemetry=TelemetrySample(v_prev=0.20, v_curr=0.0, dt=0.5, min_human_dist=1.8, zero_vel_duration=3.5),
        )

        print("\n" + "#" * 78)
        print("# 实验演练二：狭窄门洞三轮自进化闭环 (验证无权重微调下的“越走越聪明”)")
        print("#" * 78)

        doorway_snap = SensorSnapshot(
            activity_tag="狭窄门洞迎面",
            layout_desc="正前方1.5m单人迎面走出",
            topology_desc="门洞宽度0.9m两侧受限",
        )

        # 第 1 轮: 仅靠 L1 通用靠右减速 -> 门洞卡死触发 Freezing_Deadlock -> A4 写入 L2
        system.step(
            title="门洞第 1 轮 (冷启动踩坑 -> A3 抓到冻结死锁 -> A4 蒸馏经验写入 L2)",
            snap=doorway_snap,
            sim_telemetry=TelemetrySample(v_prev=0.20, v_curr=0.01, dt=0.5, min_human_dist=0.75, zero_vel_duration=4.2),
        )

        # 第 2 轮: L2 动态经验生效 -> VLM 改出 STOP 门外让行 -> 零异常通过 -> 回填语义缓存
        system.step(
            title="门洞第 2 轮 (L2 避坑经验生效 -> 门外完全停等 -> 零异常并回填缓存)",
            snap=doorway_snap,
            sim_telemetry=TelemetrySample(v_prev=0.20, v_curr=0.0, dt=0.5, min_human_dist=1.4, zero_vel_duration=3.5),
        )

        # 第 3 轮: 再遇同类门洞 -> 毫秒级 Cache Hit 肌肉记忆！
        system.step(
            title="门洞第 3 轮 (形成肌肉记忆 -> 快通道毫秒级瞬间停等礼让)",
            snap=doorway_snap,
            sim_telemetry=TelemetrySample(v_prev=0.20, v_curr=0.0, dt=0.5, min_human_dist=1.5, zero_vel_duration=3.2),
        )

        print("\n" + "=" * 78)
        print(f"📊 运行总结 | 语义缓存库规模: {system.cache_store.size()} 条 | L2 自进化经验库规模: {system.memory_store.l2_count()} 条")
        print("=" * 78)
    finally:
        system.close()


if __name__ == "__main__":
    run_mvp_demo()
