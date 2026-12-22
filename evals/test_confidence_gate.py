"""Decision routing must always require a qualified human reviewer."""
import sys

sys.path.insert(0, __file__.rsplit("/evals/", 1)[0])
import claims_auth_hybrid_rag_confidence_circuitbreaker as claims  # noqa: E402


def _state(action, confidence, top_sim=0.0, rule_flags=None):
    return {
        "llm_output": {"recommended_action": action, "rationale": "r", "confidence": confidence},
        "similar_cases": [{"id": "x", "dense_score": top_sim}] if top_sim else [],
        "rule_fraud_flags": rule_flags or [],
    }


def test_high_confidence_recommendations_always_route_to_human_review():
    for action, confidence, top_similarity in (
        ("approve", 1.0, 0.0),
        ("flag_for_siu", 1.0, 1.0),
        ("approve", 0.1, 0.0),
    ):
        state = _state(action, confidence, top_sim=top_similarity)
        assert claims.route_after_confidence_gate(state) == "queue_for_human_review"
        assert "human_review" in claims.confidence_decision_gate(state)["log"][0]


def test_only_model_flag_adds_a_review_flag():
    clean = claims.confidence_decision_gate(_state("approve", 0.99))
    flagged = claims.confidence_decision_gate(_state("flag_for_siu", 0.99))

    assert clean["fraud_flags"] == []
    assert any(flag.startswith("llm_recommended_review") for flag in flagged["fraud_flags"])
