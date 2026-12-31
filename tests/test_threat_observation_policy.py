from node_runtime.processing.response_selector import ResponseSelector
from node_runtime.processing.threat_assessment import ThreatAssessor
from shared.models.events import Detection


def make_assessor():
    return ThreatAssessor(
        tier1_labels={"person", "dog"},
        tier2_labels={"gun", "knife"},
        min_confidence=0.4,
    )


def test_person_and_dog_presence_are_observations():
    assessor = make_assessor()
    person = assessor.evaluate([Detection("person", 0.9, (10, 10, 90, 180))])
    dog = assessor.evaluate([Detection("dog", 0.9, (10, 10, 90, 90))])

    assert person.tier == "none"
    assert person.labels == ["person"]
    assert person.reason == "presence_without_threat_evidence"
    assert dog.tier == "none"
    assert dog.labels == ["dog"]
    assert dog.reason == "presence_without_threat_evidence"


def test_unassociated_weapon_is_preserved_as_observation():
    assessment = make_assessor().evaluate([
        Detection("knife", 0.8, (300, 300, 330, 360)),
    ])
    assert assessment.tier == "none"
    assert assessment.is_weapon is True
    assert assessment.labels == ["knife"]
    assert assessment.reason == "weapon_without_person_association"


def test_person_weapon_box_association_is_review_candidate_only():
    assessor = make_assessor()
    assessment = assessor.evaluate([
        Detection("person", 0.86, (100, 100, 250, 300)),
        Detection("knife", 0.78, (140, 170, 150, 190)),
    ])
    assert assessment.tier == "tier2"
    assert assessment.reason == "person_weapon_spatial_association"

    selector = ResponseSelector(siren_enabled=True, led_enabled=True)
    actions = selector.select_response(assessment)
    assert actions["alert_backend"] is True
    assert actions["alert_telegram"] is True
    assert actions["siren"] is False
    assert actions["strobe"] is False
    assert actions["escalate_emergency"] is False


def test_weapon_outside_person_box_does_not_create_review_candidate():
    assessment = make_assessor().evaluate([
        Detection("person", 0.86, (100, 100, 250, 300)),
        Detection("knife", 0.78, (400, 400, 430, 460)),
    ])
    assert assessment.tier == "none"
    assert assessment.reason == "weapon_without_person_association"
