import asyncio

from agents.agent_orchestrator import (
    AgentOrchestrator, AgentType, GeneralAgent, ObstetricAgent, Request,
)
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel


class FakeClient:
    class Messages:
        async def create(self, **kwargs):
            return type("Response", (), {"content": [{"type": "text", "text": "健康教育回复"}]})()

    def __init__(self):
        self.messages = self.Messages()


def recognizer():
    value = IntentRecognizer.__new__(IntentRecognizer)
    return value


def test_obstetric_emergency_is_deterministic_and_negation_is_respected():
    value = recognizer()
    assert value._pattern_recognize("孕35周，胎动明显减少，几乎感觉不到")["intent"] is IntentCategory.EMERGENCY
    assert value._urgency("孕35周，胎动明显减少", IntentCategory.EMERGENCY) is UrgencyLevel.CRITICAL
    assert value._is_obstetric_emergency("孕38周疑似破水，液体持续流出") is True
    assert value._is_obstetric_emergency("目前没有阴道大量出血，只是想咨询产检") is False
    assert value._is_obstetric_emergency("目前没有破水，也没有规律宫缩") is False


def test_obstetric_entities_cover_triage_fields():
    entities = recognizer()._extract_entities("我怀孕24周，血压165/112，体温38.5度，还有头痛眼花")
    assert entities["gestational_age"] == ["怀孕24周"]
    assert entities["blood_pressure"] == ["165/112"]
    assert entities["temperature"] == ["38.5"]
    assert set(entities["symptom"]) >= {"头痛", "眼花"}


def test_obstetric_request_routes_to_specialist():
    orchestrator = AgentOrchestrator.__new__(AgentOrchestrator)
    orchestrator._pool = {
        AgentType.GENERAL: [GeneralAgent(FakeClient(), "test")],
        AgentType.OBSTETRIC: [ObstetricAgent(FakeClient(), "test")],
    }
    request = Request(
        message="我孕24周，想了解这个阶段的注意事项", user_id="u", conv_id="c",
        intent=IntentCategory.OBSTETRIC, intent_group="obstetric", urgency=UrgencyLevel.LOW,
        intent_confidence=.95, entities={"gestational_age": ["孕24周"]},
    )
    decision = orchestrator._route_decision(request)
    assert decision.primary_agent is AgentType.OBSTETRIC
    assert decision.supporting_agents == []


def test_obstetric_agent_has_isolated_tool_scope_and_role_packet():
    agent = ObstetricAgent(FakeClient(), "test")
    request = Request(
        message="孕24周头痛", user_id="u", conv_id="c", intent=IntentCategory.SYMPTOM_QUERY,
        urgency=UrgencyLevel.LOW, entities={"gestational_age": ["孕24周"], "symptom": ["头痛"]},
    )
    assert set(agent.get_tools()) == {"assess_obstetric_context"}
    packet = agent._build_role_packet(request)
    assert "obstetric_context" in packet and "孕24周" in packet
