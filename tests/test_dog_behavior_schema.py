import unittest

from ml_pipeline.taxonomy.dog_behavior_schema import (
    NON_STANDALONE_THREAT_CUES,
    DogBehaviorEvent,
    DogBehaviorEventType,
    DogThreatAssessment,
    DogThreatState,
    InteractionTarget,
    validate_dog_assessment_evidence,
)


def make_event(**overrides):
    fields = {
        "event_id": "event-1",
        "source_group_id": "source-1",
        "source_clip_id": "clip-1",
        "actor_id": "dog-1",
        "event_type": DogBehaviorEventType.BITE_AND_HOLD,
        "start_ms": 1000,
        "end_ms": 1800,
        "target_kind": InteractionTarget.DOG,
        "target_id": "dog-2",
        "annotator_confidence": 0.9,
    }
    fields.update(overrides)
    return DogBehaviorEvent(**fields)


def make_assessment(**overrides):
    fields = {
        "assessment_id": "assessment-1",
        "source_group_id": "source-1",
        "source_clip_id": "clip-1",
        "target_kind": InteractionTarget.DOG,
        "state": DogThreatState.THREAT,
        "evidence_event_ids": ("event-1",),
        "observation_start_ms": 500,
        "observation_end_ms": 2500,
        "observation_complete": True,
        "reviewer_id": "reviewer-1",
        "reviewer_confidence": 0.85,
    }
    fields.update(overrides)
    return DogThreatAssessment(**fields)


class DogBehaviorSchemaTests(unittest.TestCase):
    def test_event_requires_source_and_valid_interval(self):
        with self.assertRaisesRegex(ValueError, "source_group_id"):
            make_event(source_group_id="")
        with self.assertRaisesRegex(ValueError, "event interval"):
            make_event(start_ms=1800, end_ms=1800)

    def test_event_confidence_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "annotator_confidence"):
            make_event(annotator_confidence=1.1)

    def test_interaction_target_is_explicit_and_not_collapsed(self):
        dog_event = make_event(target_kind=InteractionTarget.DOG)
        human_event = make_event(
            event_id="event-human",
            target_kind=InteractionTarget.HUMAN,
            target_id="person-1",
        )
        self.assertIs(dog_event.target_kind, InteractionTarget.DOG)
        self.assertIs(human_event.target_kind, InteractionTarget.HUMAN)
        self.assertIsNot(dog_event.target_kind, human_event.target_kind)

    def test_threat_assessment_requires_referenced_observable_evidence(self):
        with self.assertRaisesRegex(ValueError, "explicit evidence"):
            make_assessment(evidence_event_ids=())

    def test_not_threat_requires_complete_observation(self):
        with self.assertRaisesRegex(ValueError, "complete observation"):
            make_assessment(
                state=DogThreatState.NOT_THREAT,
                evidence_event_ids=(),
                observation_complete=False,
            )

    def test_uncertain_requires_abstention_reason(self):
        with self.assertRaisesRegex(ValueError, "abstention_reason"):
            make_assessment(
                state=DogThreatState.UNCERTAIN,
                evidence_event_ids=(),
                abstention_reason=" ",
            )

    def test_ambiguous_cues_alone_cannot_validate_a_threat_assessment(self):
        growl = make_event(
            event_type=DogBehaviorEventType.GROWL,
            target_kind=InteractionTarget.DOG,
        )
        with self.assertRaisesRegex(ValueError, "ambiguous contextual cues alone"):
            validate_dog_assessment_evidence(make_assessment(), [growl])

    def test_event_and_assessment_timestamps_must_be_integer_milliseconds(self):
        with self.assertRaisesRegex(ValueError, "integer milliseconds"):
            make_event(start_ms=1.5)
        with self.assertRaisesRegex(ValueError, "integer milliseconds"):
            make_assessment(observation_end_ms=2500.5)

    def test_ambiguous_cues_are_explicitly_not_standalone_threats(self):
        self.assertIn(DogBehaviorEventType.GROWL, NON_STANDALONE_THREAT_CUES)
        self.assertIn(DogBehaviorEventType.GUTTURAL_GROWL, NON_STANDALONE_THREAT_CUES)
        self.assertIn(DogBehaviorEventType.STARE, NON_STANDALONE_THREAT_CUES)
        self.assertIn(DogBehaviorEventType.STAND_OVER, NON_STANDALONE_THREAT_CUES)

    def test_assessment_evidence_must_match_source_window_and_target(self):
        event = make_event()
        assessment = make_assessment()
        validate_dog_assessment_evidence(assessment, [event])

        with self.assertRaisesRegex(ValueError, "different source group"):
            validate_dog_assessment_evidence(
                make_assessment(),
                [make_event(source_group_id="another-source")],
            )

        with self.assertRaisesRegex(ValueError, "conflicting interaction target"):
            validate_dog_assessment_evidence(
                make_assessment(),
                [make_event(target_kind=InteractionTarget.HUMAN, target_id="person-1")],
            )

        with self.assertRaisesRegex(ValueError, "outside the assessment window"):
            validate_dog_assessment_evidence(
                make_assessment(observation_start_ms=2500, observation_end_ms=4000),
                [event],
            )


if __name__ == "__main__":
    unittest.main()
