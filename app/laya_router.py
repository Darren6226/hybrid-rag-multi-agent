"""本地 Laya 快速路由。

仅在 ROUTER_BACKEND=laya 且首轮路由时启用；规则命中、模型高置信度时直接
给出路由，否则返回 None，由 Supervisor 回退到既有的 LLM 路由。
"""

import logging
import re
import threading
from dataclasses import dataclass
from typing import Optional

from app.config import LAYA_CONFIDENCE_THRESHOLD, LAYA_MODEL_PATH

logger = logging.getLogger(__name__)

ZH_TO_EN = {
    "结构化查询": "sqler",
    "图谱关系检索": "graph_kg",
    "向量文档检索": "vec_kg",
    "闲聊": "chat",
    "代码计算": "coder",
}

# 5 个选项的描述总长度必须控制在 head_max_len=256 tokens 以内。
CRITERIA = {
    "结构化查询": "查数值、销量、份额、利润、客户、排名；不做计算或画图",
    "图谱关系检索": "合作、供应、竞争、子公司、业务地区；问实体关系",
    "向量文档检索": "技术细节、产品特点、战略、论文方法；问描述",
    "闲聊": "问候、感谢、告别、自我介绍、功能、身份、使用方法、总结对话",
    "代码计算": (
        "计算、比较、求差值或比例或增长率、编程、统计汇总、"
        "绘制图表（柱状图、折线图、饼图、雷达图、趋势图）"
    ),
}
INSTRUCTIONS = "根据问题选择最合适的数据源。"

# 高精度确定性规则：只处理 coder / chat 的明确触发词。
# 实验证据（仅在 ROUTER_BACKEND=laya 时生效，默认 llm 后端不会触发）：
#   60 条留出集 Laya 零样本 78.3% -> 叠加规则 80.0%，其中 coder 33.3% -> 41.7%；
#   改写 100 题 74.0% -> 91.0%、模板 120 题 81.7% -> 91.7%，但增益主要来自调参集，
#   留出集仅 +1.7pp，说明规则对训练分布存在过拟合。保留用于方案对比与消融复现。
CODER_PATTERNS = [
    r"计算",
    r"用\s*python",
    r"用代码",
    r"编程",
    r"绘制",
    r"画一",
    r"画个",
    r"画图",
    r"柱状图",
    r"折线图",
    r"饼图",
    r"雷达图",
    r"趋势图",
    r"图表",
    r"(比较|对比).*(营收|收入|利润|增长|销量|份额|差距|差异|成本|投入)",
    r"求.*(增长率|比例|占比|差值|差额|总和|平均)",
    r"(计算|求|算出).*(增长率|比例|占比|差值|差额|总和|平均)",
    r"(增长率|复合年增长率|差值|差额).*(如何计算|怎么计算)",
    r"统计.*(汇总|分布|占比|增长率)",
    r"按.*(季度|月|年).*(汇总|统计)",
    r"(差异|差距).*(多大|多少|如何)",
    r"总和",
    r"数据.*分布",
    r"展示.*(图|趋势)",
]

CHAT_PATTERNS = [
    r"^(你好|您好|嗨|hi|hello)",
    r"谢谢|感谢",
    r"再见|拜拜|告辞",
    r"你是谁|你的身份|自我介绍|介绍你自己",
    r"(你|您|系统|平台).*(能做什么|有什么功能|有哪些功能|怎么用|如何使用|支持哪些|查询哪些信息|查哪些数据)",
    r"有哪些功能可以使用|功能.*使用",
    r"总结.*(对话|刚才)|我们.*聊了什么|我刚才.*(问|说)|概括.*对话",
    r"天气|几点|现在是什么时间",
    r"需要我帮忙|你的情况",
]

_CODER_RE = [re.compile(pattern, re.I) for pattern in CODER_PATTERNS]
_CHAT_RE = [re.compile(pattern, re.I) for pattern in CHAT_PATTERNS]

_agent = None
_agent_lock = threading.Lock()
_agent_load_failed = False


@dataclass(frozen=True)
class RoutingDecision:
    next: str
    confidence: float
    source: str  # "rule" | "laya"


def _load_agent():
    """懒加载 Laya 模型；失败后不再重试，调用方回退 LLM。"""
    global _agent, _agent_load_failed
    if _agent is not None or _agent_load_failed:
        return _agent
    with _agent_lock:
        if _agent is not None or _agent_load_failed:
            return _agent
        try:
            import laya

            _agent = laya.Agent(LAYA_MODEL_PATH)
            _agent.predict(
                "小米有哪些合作伙伴",
                {"route": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA}},
            )
            logger.info("[Laya] 模型加载完成: %s", LAYA_MODEL_PATH)
        except Exception as error:  # noqa: BLE001 - 缺失依赖/模型时降级
            _agent_load_failed = True
            logger.warning("[Laya] 模型加载失败，回退 LLM: %s", str(error)[:200])
        return _agent


def _rule_route(question: str) -> Optional[RoutingDecision]:
    text = (question or "").strip()
    if not text:
        return None
    for pattern in _CODER_RE:
        if pattern.search(text):
            return RoutingDecision("coder", 1.0, "rule")
    for pattern in _CHAT_RE:
        if pattern.search(text):
            return RoutingDecision("chat", 1.0, "rule")
    return None


def _confidence(answer: dict) -> Optional[float]:
    confidence = answer.get("confidence")
    if confidence is None:
        probabilities = answer.get("probabilities") or {}
        confidence = max(probabilities.values()) if probabilities else None
    if confidence is None:
        return None
    return max(0.0, min(1.0, float(confidence)))


def route_with_laya(question: str) -> Optional[RoutingDecision]:
    """返回本地路由决策；None 表示需要回退 LLM。"""
    if not isinstance(question, str):
        question = str(question)
    rule = _rule_route(question)
    if rule is not None:
        logger.info("[Laya] 规则命中: %s -> %s", question[:40], rule.next)
        return rule

    agent = _load_agent()
    if agent is None:
        return None

    try:
        output = agent.predict(
            question,
            {"route": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA}},
        )
        answer = output["answers"]["route"]
        label = answer.get("choice")
        next_worker = ZH_TO_EN.get(label)
        confidence = _confidence(answer)
        if next_worker is None or confidence is None:
            logger.info("[Laya] 无效输出，回退 LLM: label=%s confidence=%s", label, confidence)
            return None
        if confidence < LAYA_CONFIDENCE_THRESHOLD:
            logger.info(
                "[Laya] 置信度不足 %.3f < %.3f，回退 LLM",
                confidence,
                LAYA_CONFIDENCE_THRESHOLD,
            )
            return None
        logger.info("[Laya] 决策: %s (confidence=%.3f)", next_worker, confidence)
        return RoutingDecision(next_worker, confidence, "laya")
    except Exception as error:  # noqa: BLE001 - 推理失败时降级
        logger.warning("[Laya] 推理失败，回退 LLM: %s", str(error)[:200])
        return None


def set_agent_for_tests(agent) -> None:
    """测试注入用：跳过真实模型加载。"""
    global _agent, _agent_load_failed
    _agent = agent
    _agent_load_failed = False
