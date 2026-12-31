import unittest

from ml_pipeline.taxonomy.dog_behavior_schema import (
    NON_STANDALONE_THREAT_CUES,
    DogBehaviorEvent,
    DogBehaviorEventType,
    DogInteractionAssessment,
    DogInteractionContext,
    DogInteractionOutcome,
    DogThreatAssessment,
    DogThreatState,
    InteractionTarget,
    validate_dog_assessment_evidence,
    validate_dog_interaction_evidence,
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


def make_interaction_assessment(**overrides):
    fields = {
        "assessment_id": "interaction-assessment-1",
        "source_group_id": "source-1",
        "source_clip_id": "clip-1",
        "target_kind": InteractionTarget.DOG,
        "context": DogInteractionContext.PLAYFUL,
        "outcome": DogInteractionOutcome.PLAYFUL_CONTINUATION,
        "context_start_ms": 0,
        "context_end_ms": 400,
        "outcome_start_ms": 400,
        "outcome_end_ms": 1200,
        "context_event_ids": ("context-1",),
        "outcome_event_ids": ("outcome-1",),
        "context_observation_complete": True,
        "outcome_observation_complete": True,
        "reviewer_id": "reviewer-1",
        "reviewer_confidence": 0.9,
        "abstention_reason": None,
    }
    fields.update(overrides)
    return DogInteractionAssessment(**fields)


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

    def test_aggressive_context_is_separate_from_attack_outcome(self):
        assessment = make_interaction_assessment(
            context=DogInteractionContext.AGGRESSIVE,
            outcome=DogInteractionOutcome.NO_FURTHER_INTERACTION,
        )
        self.assertIs(assessment.context, DogInteractionContext.AGGRESSIVE)
        self.assertIs(assessment.outcome, DogInteractionOutcome.NO_FURTHER_INTERACTION)
        self.assertIsNot(assessment.context, DogThreatState.THREAT)

    def test_playful_neutral_and_uncertain_contexts_are_distinct(self):
        self.assertNotEqual(DogInteractionContext.PLAYFUL, DogInteractionContext.NEUTRAL)
        self.assertNotEqual(DogInteractionContext.NEUTRAL, DogInteractionContext.UNCERTAIN)

    def test_interaction_outcome_requires_separate_later_window(self):
        with self.assertRaisesRegex(ValueError, "outcome interval must begin"):
            make_interaction_assessment(outcome_start_ms=1800)

    def test_aggressive_or_playful_context_requires_observed_context_events(self):
        with self.assertRaisesRegex(ValueError, "explicit context event IDs"):
            make_interaction_assessment(
                context=DogInteractionContext.AGGRESSIVE,
                context_event_ids=(),
            )
        with self.assertRaisesRegex(ValueError, "explicit context event IDs"):
            make_interaction_assessment(
                context=DogInteractionContext.PLAYFUL,
                context_event_ids=(),
            )

    def test_incomplete_context_window_must_be_uncertain(self):
        with self.assertRaisesRegex(ValueError, "must be labelled uncertain"):
            make_interaction_assessment(context_observation_complete=False)
        uncertain = make_interaction_assessment(
            context=DogInteractionContext.UNCERTAIN,
            abstention_reason="context begins before the recording",
            context_observation_complete=False,
        )
        self.assertIs(uncertain.context, DogInteractionContext.UNCERTAIN)

    def test_playful_outcome_requires_observed_outcome_events(self):
        with self.assertRaisesRegex(ValueError, "explicit outcome event IDs"):
            make_interaction_assessment(
                outcome=DogInteractionOutcome.PLAYFUL_CONTINUATION,
                outcome_event_ids=(),
            )

    def test_attack_outcome_requires_explicit_observed_evidence(self):
        with self.assertRaisesRegex(ValueError, "explicit outcome event IDs"):
            make_interaction_assessment(
                outcome=DogInteractionOutcome.ATTACK_OR_HARM,
                outcome_event_ids=(),
            )

    def test_non_harm_continuation_requires_complete_outcome_window(self):
        with self.assertRaisesRegex(ValueError, "complete outcome window"):
            make_interaction_assessment(
                outcome=DogInteractionOutcome.NO_FURTHER_INTERACTION,
                outcome_observation_complete=False,
            )

    def test_uncertain_context_or_outcome_requires_abstention(self):
        with self.assertRaisesRegex(ValueError, "abstention_reason"):
            make_interaction_assessment(
                context=DogInteractionContext.UNCERTAIN,
                abstention_reason=None,
            )

    def test_context_and_outcome_evidence_are_validated_in_separate_windows(self):
        context_event = make_event(
            event_id="context-1",
            event_type=DogBehaviorEventType.STARE,
            start_ms=100,
            end_ms=300,
            target_kind=InteractionTarget.DOG,
        )
        outcome_event = make_event(
            event_id="outcome-1",
            event_type=DogBehaviorEventType.BITE,
            start_ms=500,
            end_ms=700,
            target_kind=InteractionTarget.DOG,
        )
        assessment = make_interaction_assessment(
            context_event_ids=("context-1",),
            outcome_event_ids=("outcome-1",),
            outcome=DogInteractionOutcome.ATTACK_OR_HARM,
        )
        validate_dog_interaction_evidence(
            assessment,
            [context_event],
            [outcome_event],
        )
        with self.assertRaisesRegex(ValueError, "outcome event"):
            validate_dog_interaction_evidence(
                assessment,
                [context_event],
                [make_event(
                    event_id="outcome-1",
                    start_ms=200,
                    end_ms=300,
                    target_kind=InteractionTarget.DOG,
                )],
            )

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
