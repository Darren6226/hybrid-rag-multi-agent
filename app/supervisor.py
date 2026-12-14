"""
Supervisor 节点 - 智能路由管理
使用 RoutingPolicyManager 实现可配置的循环检测和回退策略
"""

import logging
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import END
from app.state import AgentState, trim_history, summarize_and_trim
from app.config import supervisor_llm, summary_llm, ROUTER_BACKEND
from app.laya_router import route_with_laya
from app.routing_policy import create_default_policy, RoutingPolicyManager
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

__all__ = ["supervisor", "members", "Router", "policy_manager", "reset_supervisor"]

members = ["chat", "coder", "sqler", "graph_kg", "vec_kg"]
options = members + ["FINISH"]

# 全局策略管理器
policy_manager: RoutingPolicyManager = create_default_policy()

class Router(TypedDict):
    """Worker to route to next. If no workers needed, route to FINISH"""
    next: Literal["chat", "coder", "sqler", "graph_kg", "vec_kg", "FINISH"]


def reset_supervisor():
    """重置 Supervisor 状态（用于新问题）"""
    policy_manager.reset_for_new_query()


def _extract_worker_response_content(state: AgentState, worker_name: str) -> str:
    """提取特定代理的响应内容"""
    for msg in reversed(state["messages"]):
        if getattr(msg, "name", None) == worker_name:
            return msg.content
    return ""


def _check_worker_error(content: str, error_keywords: list) -> bool:
    """检查代理响应是否包含错误"""
    content_lower = content.lower()
    return any(keyword.lower() in content_lower for keyword in error_keywords)


def _analyze_response_quality(state: AgentState, worker_name: str) -> tuple[bool, str]:
    """
    分析代理响应质量
    返回: (是否成功, 错误信息)
    """
    content = _extract_worker_response_content(state, worker_name)

    if not content:
        return False, "No response"

    # 获取代理配置中的错误关键词
    config = policy_manager.worker_configs.get(worker_name)
    if config and config.error_keywords:
        if _check_worker_error(content, config.error_keywords):
            return False, f"Error detected in response: {content[:100]}"

    # 检查明显的失败模式
    failure_indicators = [
        "i don't know", "不知道", "无法回答", "无法找到答案",
        "no information", "没有信息",
        "error", "错误", "failed"
    ]

    for indicator in failure_indicators:
        if indicator.lower() in content.lower():
            # 如果是 chat 代理，这可能不是错误
            if worker_name == "chat":
                continue
            return False, f"Response contains failure indicator: {indicator}"

    return True, ""


def supervisor(state: AgentState):
    """
    Supervisor 路由决策函数
    结合 LLM 智能决策和策略管理器的循环检测
    """
    # 1. 识别已调用的代理
    #    只统计当前轮次（最近一条用户提问之后）的 worker 调用。
    #    多轮对话下若回溯进历史轮次，called_workers 会被上一轮污染，
    #    导致兜底A（"≥2个数据源已尝试"）误触发、sqler 等代理失去被调度机会。
    last_worker = None
    called_workers = set()
    user_question = ""

    for msg in reversed(state["messages"]):
        # name 是 Pydantic 字段恒存在，须用 is None 判断（不能用 not hasattr）
        if isinstance(msg, HumanMessage) and getattr(msg, "name", None) is None:
            user_question = msg.content
            break  # 到达本轮用户提问，停止回溯
        name = getattr(msg, "name", None)
        if name in members:
            if last_worker is None:
                last_worker = name
            called_workers.add(name)

    # 分析上一个代理的响应质量并记录（修复：必须在 last_worker 赋值之后）
    if last_worker:
        success, error_msg = _analyze_response_quality(state, last_worker)
        policy_manager.record_attempt(last_worker, success, error_msg)

    logger.info("[Supervisor] 正在分析状态...")
    logger.info("  已尝试: %s", list(called_workers) or '无')
    logger.info("  上一步: %s", last_worker or '无')
    logger.info("  策略状态: %s", policy_manager.get_routing_summary())

    # 1.5 首轮路由可选用本地 Laya 快速路径（低置信度自动回退 LLM）
    next_ = None
    if (
        ROUTER_BACKEND == "laya"
        and not called_workers
        and last_worker is None
        and user_question
    ):
        decision = route_with_laya(user_question)
        if decision is not None:
            next_ = decision.next
            logger.info(
                "[Supervisor] Laya 快速路径: %s (confidence=%.3f, source=%s)",
                decision.next,
                decision.confidence,
                decision.source,
            )

    # 2. 构建动态 System Prompt
    system_prompt = (
        "You are a supervisor tasked with managing a conversation between the"
        f" following workers: {members}.\n\n"
        "You must respond with a valid JSON object containing a 'next' field.\n\n"
        "Each worker has a specific role:\n"
        "- chat: Responds directly to user inputs using natural language.\n"
        "- coder: Run python code to display diagrams or output execution results.\n"
        "- sqler: Handle structured data, including sales records, products, and COMPETITOR ANALYSIS (market share, regions).\n"
        "- graph_kg: Graph-based knowledge retrieval, for broad/relationship questions.\n"
        "- vec_kg: Vector-based semantic retrieval, for detailed/fine-grained questions.\n\n"
        "ROUTING GUIDELINES:\n\n"
        "## Termination (highest priority — check BEFORE any dispatch decision):\n"
        "- The request is FULLY ANSWERED when the conversation already contains concrete facts that address\n"
        "  the user's question: specific names, numbers, dates, percentages, technical specs, model names,\n"
        "  feature lists. Vague or placeholder answers do NOT count.\n"
        "- A worker reply that says it lacks relevant data (e.g. \"数据库不包含\", \"暂无相关信息\",\n"
        "  \"no relevant data\") means that worker is EXHAUSTED for this query — do NOT route back to it.\n"
        "- Do NOT continue searching just because a worker's reply mentions that \"more details could be\n"
        "  extracted\" or offers to drill deeper. If the core question is already answered, FINISH.\n"
        "- After 2 or more workers have contributed complementary factual information, route to chat for\n"
        "  a final synthesized reply, then FINISH. Do not keep searching after the synthesis.\n\n"
        "## Worker dispatch (only if the request is NOT yet fully answered):\n"
        "0. For entity/factual questions (介绍/是什么/有哪些), try vec_kg or graph_kg first.\n"
        "1. For market-share / competitor questions, prefer sqler.\n"
        "2. If a worker indicates it doesn't know or has no data, try one other worker, then route to chat.\n"
        "3. Never call the same worker twice for the same query.\n"
    )

    # 添加历史错误信息
    if policy_manager.state.worker_errors:
        error_summary = "\nRecent worker errors:\n"
        for worker, errors in policy_manager.state.worker_errors.items():
            if errors:
                error_summary += f"- {worker}: {errors[-1][:100]}...\n"
        system_prompt += error_summary

    # 近期完整 + 远期摘要：超过阈值时压缩旧消息，近期保持完整
    # state_updates 非 None 时包含 RemoveMessage + 摘要 SystemMessage，
    # 返回后由 add_messages reducer 更新 checkpoint（删除旧消息 + 插入摘要）
    effective_messages, state_updates = summarize_and_trim(state["messages"], summary_llm)
    if next_ is None:
        messages = [{"role": "system", "content": system_prompt}] + effective_messages
        # 使用 supervisor_llm（支持 JSON 模式）
        response = supervisor_llm.with_structured_output(Router).invoke(messages)
        next_ = response["next"]
        logger.info("[Supervisor] LLM 建议：%s", next_)

    # 3. 策略管理器干预 (仅保留回退逻辑)
    if next_ != "FINISH" and next_ != END:
        # 防止连续调用同一代理
        if next_ == last_worker:
            logger.info("[Supervisor] 防止循环：避免连续调用 %s", next_)
            fallback = policy_manager.get_fallback_worker(
                failed_worker=next_,
                called_workers=called_workers,
                last_worker=last_worker
            )
            if fallback:
                next_ = fallback
            else:
                next_ = "FINISH"

    # 4. 硬性兜底规则（不依赖 LLM 输出，防止认知偏差导致的无限循环）

    # 兜底 A: 数据类 worker 中 ≥2 个已尝试且全部明确声明"没有相关数据" → 强制 chat
    #         ("没有数据"的判断基于明确否定关键词，比判断"是否完整"可靠得多)
    if next_ not in ("FINISH", END, "chat"):
        _NO_DATA_KEYWORDS = ["不包含", "没有相关", "暂无", "未找到",
                             "does not contain", "no relevant", "no information about",
                             "数据库中不包含"]
        data_workers_tried = called_workers & {"graph_kg", "vec_kg", "sqler"}
        if len(data_workers_tried) >= 2:
            all_no_data = True
            for w in data_workers_tried:
                content = _extract_worker_response_content(state, w)
                if content and not any(kw in content for kw in _NO_DATA_KEYWORDS):
                    all_no_data = False
                    break
            if all_no_data:
                logger.info("[Supervisor] 兜底A: %d 个数据源均无匹配，路由到 chat",
                            len(data_workers_tried))
                next_ = "chat"

    # 兜底 B: 全局最大轮次上限。超过 MAX_TURNS 后强制 chat → FINISH。
    #         3 轮足以覆盖最优路径（1-2 个数据源 + 1 次 chat 融合）。
    MAX_TURNS = 3
    current_turn = policy_manager.state.total_turns
    if next_ not in ("FINISH", END) and current_turn >= MAX_TURNS:
        logger.info("[Supervisor] 兜底B: 超过最大轮次 (%d)，强制%s",
                    MAX_TURNS, "chat" if "chat" not in called_workers else "FINISH")
        if "chat" not in called_workers:
            next_ = "chat"
        else:
            next_ = "FINISH"

    # 轮次递进
    policy_manager.tick()

    logger.info("[Supervisor] 最终决策: 调度 [%s]", next_)

    if next_ == "FINISH":
        next_ = END

    result = {"next": next_}
    if state_updates:
        result["messages"] = state_updates
    return result
