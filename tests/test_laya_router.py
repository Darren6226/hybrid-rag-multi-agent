"""Laya 路由模块单元测试（不加载真实模型）。"""

import pytest

from app.laya_router import (
    CRITERIA,
    RoutingDecision,
    route_with_laya,
    set_agent_for_tests,
)


class FakeAgent:
    def __init__(self, label: str, confidence: float):
        self.label = label
        self.confidence = confidence

    def predict(self, question, questions, **kwargs):
        return {
            "answers": {
                "route": {
                    "choice": self.label,
                    "confidence": self.confidence,
                }
            }
        }


@pytest.fixture(autouse=True)
def _reset_agent():
    set_agent_for_tests(None)
    yield
    set_agent_for_tests(None)


def test_coder_rule_hits_before_model():
    decision = route_with_laya("计算小米和华为的营收增长率")
    assert decision == RoutingDecision("coder", 1.0, "rule")


def test_chat_rule_hits_before_model():
    decision = route_with_laya("你好")
    assert decision == RoutingDecision("chat", 1.0, "rule")


def test_laya_label_mapping():
    set_agent_for_tests(FakeAgent("图谱关系检索", 0.9))
    decision = route_with_laya("小米有哪些合作伙伴")
    assert decision == RoutingDecision("graph_kg", 0.9, "laya")


def test_low_confidence_falls_back():
    set_agent_for_tests(FakeAgent("向量文档检索", 0.3))
    assert route_with_laya("小米有哪些技术") is None


def test_invalid_label_falls_back():
    set_agent_for_tests(FakeAgent("未知标签", 0.9))
    assert route_with_laya("小米有哪些技术") is None


def test_criteria_stay_compact():
    total = sum(len(label) + len(description) for label, description in CRITERIA.items())
    assert total < 256
