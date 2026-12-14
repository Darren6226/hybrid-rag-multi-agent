"""Supervisor 的 Laya 快速路径集成测试。"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.laya_router import RoutingDecision
from app.supervisor import policy_manager, reset_supervisor, supervisor


@pytest.fixture(autouse=True)
def _reset_policy():
    reset_supervisor()
    yield
    reset_supervisor()


@patch("app.supervisor.supervisor_llm")
@patch("app.supervisor.route_with_laya")
def test_laya_decision_skips_llm(mock_route, mock_llm, monkeypatch):
    monkeypatch.setattr("app.supervisor.ROUTER_BACKEND", "laya")
    mock_route.return_value = RoutingDecision("graph_kg", 0.9, "laya")

    result = supervisor({"messages": [HumanMessage(content="小米有哪些合作伙伴？")]})

    assert result["next"] == "graph_kg"
    mock_llm.with_structured_output.assert_not_called()


@patch("app.supervisor.supervisor_llm")
@patch("app.supervisor.route_with_laya")
def test_laya_low_confidence_falls_back_to_llm(mock_route, mock_llm, monkeypatch):
    monkeypatch.setattr("app.supervisor.ROUTER_BACKEND", "laya")
    mock_route.return_value = None
    structured = MagicMock()
    structured.invoke.return_value = {"next": "vec_kg"}
    mock_llm.with_structured_output.return_value = structured

    result = supervisor({"messages": [HumanMessage(content="小米有哪些技术？")]})

    assert result["next"] == "vec_kg"
    mock_llm.with_structured_output.assert_called_once()


@patch("app.supervisor.supervisor_llm")
@patch("app.supervisor.route_with_laya")
def test_laya_only_used_on_first_turn(mock_route, mock_llm, monkeypatch):
    monkeypatch.setattr("app.supervisor.ROUTER_BACKEND", "laya")
    structured = MagicMock()
    structured.invoke.return_value = {"next": "chat"}
    mock_llm.with_structured_output.return_value = structured

    state = {
        "messages": [
            HumanMessage(content="小米有哪些合作伙伴？"),
            AIMessage(content="小米与高通、三星合作。", name="graph_kg"),
        ]
    }
    result = supervisor(state)

    assert result["next"] == "chat"
    mock_route.assert_not_called()
    mock_llm.with_structured_output.assert_called_once()


@patch("app.supervisor.supervisor_llm")
@patch("app.supervisor.route_with_laya")
def test_llm_backend_does_not_call_laya(mock_route, mock_llm, monkeypatch):
    monkeypatch.setattr("app.supervisor.ROUTER_BACKEND", "llm")
    structured = MagicMock()
    structured.invoke.return_value = {"next": "chat"}
    mock_llm.with_structured_output.return_value = structured

    result = supervisor({"messages": [HumanMessage(content="你好")]})

    assert result["next"] == "chat"
    mock_route.assert_not_called()
