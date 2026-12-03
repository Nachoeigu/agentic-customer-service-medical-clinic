from __future__ import annotations

from clinic_agent.knowledge import LocalFAQKnowledgeBase


def test_parking_question_is_found(knowledge: LocalFAQKnowledgeBase) -> None:
    results = knowledge.search("Is there parking available at the clinic?")
    assert results
    assert "parking" in results[0].question.lower()


def test_insurance_question_is_found(knowledge: LocalFAQKnowledgeBase) -> None:
    results = knowledge.search("Which insurance plans do you accept?")
    assert results
    assert "insurance" in results[0].answer.lower()


def test_unrelated_question_returns_nothing(knowledge: LocalFAQKnowledgeBase) -> None:
    assert knowledge.search("quantum flux capacitor") == []


def test_empty_question_returns_nothing(knowledge: LocalFAQKnowledgeBase) -> None:
    assert knowledge.search("   ") == []
