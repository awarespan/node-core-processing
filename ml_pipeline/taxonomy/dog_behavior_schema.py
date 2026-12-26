"""Versioned annotation contract for observable dog behaviour and threat review.

This module defines annotation records only. It does not infer aggression or
threat from posture, vocalisation, breed, facial emotion, or a single cue.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Tuple


class InteractionTarget(str, Enum):
    DOG = "dog"
    HUMAN = "human"
    UNKNOWN = "unknown"


class DogThreatState(str, Enum):
    THREAT = "threat"
    NOT_THREAT = "not_threat"
    UNCERTAIN = "uncertain"


class DogBehaviorEventType(str, Enum):
    # Physical contact/attack events informed by the PLOS ethogram.
    BITE = "physical.bite"
    BITE_AND_HOLD = "physical.bite_and_hold"
    BITING_FIXATED = "physical.biting_fixated"
    BITE_AND_SHAKE = "physical.bite_and_shake"
    REGRIP = "physical.regrip"
    KNOCKDOWN = "physical.knockdown"
    PINNING = "physical.pinning"

    # Interaction/posture events. These are not standalone threat labels.
    CLASP = "interaction.clasp"
    CLASP_AND_THRUST = "interaction.clasp_and_thrust"
    CLASPING_FIXATED = "interaction.clasping_fixated"
    HEAD_OVER = "posture.head_over"
    RIDE_UP = "posture.ride_up"
    STAND_OVER = "posture.stand_over"
    STARE = "posture.stare"
    T_POSITION_DOMINANT = "posture.t_position_dominant"

    # Vocal and social-investigation events. These are not standalone threats.
    GROWL = "vocal.growl"
    GUTTURAL_GROWL = "vocal.guttural_growl"
    INSPECT = "social.inspect"
    SNIFF = "social.sniff"
    AVOID = "social.avoid"


NON_STANDALONE_THREAT_CUES: Tuple[DogBehaviorEventType, ...] = (
    DogBehaviorEventType.GROWL,
    DogBehaviorEventType.GUTTURAL_GROWL,
    DogBehaviorEventType.STARE,
    DogBehaviorEventType.HEAD_OVER,
    DogBehaviorEventType.STAND_OVER,
    DogBehaviorEventType.RIDE_UP,
    DogBehaviorEventType.T_POSITION_DOMINANT,
    DogBehaviorEventType.CLASP,
    DogBehaviorEventType.CLASP_AND_THRUST,
    DogBehaviorEventType.CLASPING_FIXATED,
    DogBehaviorEventType.AVOID,
)


@dataclass(frozen=True)
class DogBehaviorEvent:
    """One time-bounded, visibly/audibly observable event in a source clip."""

    event_id: str
    source_group_id: str
    source_clip_id: str
    actor_id: str
    event_type: DogBehaviorEventType
    start_ms: int
    end_ms: int
    target_kind: InteractionTarget = InteractionTarget.UNKNOWN
    target_id: str | None = None
    annotator_confidence: float = 1.0
    annotator_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("event_id", "source_group_id", "source_clip_id", "actor_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.event_type, DogBehaviorEventType):
            raise ValueError("event_type must be a DogBehaviorEventType")
        if not isinstance(self.target_kind, InteractionTarget):
            raise ValueError("target_kind must be an InteractionTarget")
        if (
            isinstance(self.start_ms, bool)
            or isinstance(self.end_ms, bool)
            or not isinstance(self.start_ms, int)
            or not isinstance(self.end_ms, int)
            or self.start_ms < 0
            or self.end_ms <= self.start_ms
        ):
            raise ValueError("event interval must use integer milliseconds with 0 <= start < end")
        if (
            isinstance(self.annotator_confidence, bool)
            or not isinstance(self.annotator_confidence, (int, float))
            or not 0.0 <= self.annotator_confidence <= 1.0
        ):
            raise ValueError("annotator_confidence must be a finite number within [0, 1]")
        if self.target_id is not None and (
            not isinstance(self.target_id, str) or not self.target_id.strip()
        ):
            raise ValueError("target_id must be a non-empty string when provided")
        if self.annotator_id is not None and (
            not isinstance(self.annotator_id, str) or not self.annotator_id.strip()
        ):
            raise ValueError("annotator_id must be non-empty when provided")
        if self.target_id == self.actor_id:
            raise ValueError("actor_id and target_id must identify different entities")


@dataclass(frozen=True)
class DogThreatAssessment:
    """Human-reviewed clip/window assessment; never auto-derived from one event."""

    assessment_id: str
    source_group_id: str
    source_clip_id: str
    target_kind: InteractionTarget
    state: DogThreatState
    evidence_event_ids: Tuple[str, ...]
    observation_start_ms: int
    observation_end_ms: int
    observation_complete: bool
    reviewer_id: str
    reviewer_confidence: float
    abstention_reason: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "assessment_id",
            "source_group_id",
            "source_clip_id",
            "reviewer_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.target_kind, InteractionTarget):
            raise ValueError("target_kind must be an InteractionTarget")
        if not isinstance(self.state, DogThreatState):
            raise ValueError("state must be a DogThreatState")
        if (
            isinstance(self.observation_start_ms, bool)
            or isinstance(self.observation_end_ms, bool)
            or not isinstance(self.observation_start_ms, int)
            or not isinstance(self.observation_end_ms, int)
            or self.observation_start_ms < 0
            or self.observation_end_ms <= self.observation_start_ms
        ):
            raise ValueError("observation interval must use integer milliseconds with 0 <= start < end")
        if not isinstance(self.observation_complete, bool):
            raise ValueError("observation_complete must be a boolean")
        if (
            isinstance(self.reviewer_confidence, bool)
            or not isinstance(self.reviewer_confidence, (int, float))
            or not 0.0 <= self.reviewer_confidence <= 1.0
        ):
            raise ValueError("reviewer_confidence must be a finite number within [0, 1]")
        if not isinstance(self.evidence_event_ids, tuple):
            raise ValueError("evidence_event_ids must be a tuple")
        if len(set(self.evidence_event_ids)) != len(self.evidence_event_ids):
            raise ValueError("evidence_event_ids must not contain duplicates")
        if any(
            not isinstance(event_id, str) or not event_id.strip()
            for event_id in self.evidence_event_ids
        ):
            raise ValueError("evidence_event_ids must be non-empty strings")
        if self.abstention_reason is not None and not isinstance(self.abstention_reason, str):
            raise ValueError("abstention_reason must be a string when provided")
        if self.state is DogThreatState.THREAT and not self.evidence_event_ids:
            raise ValueError("threat assessments require explicit evidence event IDs")
        if self.state is DogThreatState.NOT_THREAT and not self.observation_complete:
            raise ValueError(
                "not_threat requires a complete observation window; otherwise use uncertain"
            )
        if self.state is DogThreatState.UNCERTAIN and not (
            self.abstention_reason and self.abstention_reason.strip()
        ):
            raise ValueError("uncertain assessments require an abstention_reason")


class DogInteractionContext(str, Enum):
    """Human-reviewed social context; this is not a threat/outcome label."""

    AGGRESSIVE = "aggressive"
    PLAYFUL = "playful"
    NEUTRAL = "neutral"
    UNCERTAIN = "uncertain"


class DogInteractionOutcome(str, Enum):
    """Observed continuation/outcome after the context window."""

    ATTACK_OR_HARM = "attack_or_harm"
    PLAYFUL_CONTINUATION = "playful_continuation"
    NO_FURTHER_INTERACTION = "no_further_interaction"
    OTHER = "other"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class DogInteractionAssessment:
    """Separate context and later outcome labels for one observed interaction.

    Aggressive context is not automatically equivalent to an attack or harm
    outcome, and neither label automatically creates a DogThreatAssessment.
    """

    assessment_id: str
    source_group_id: str
    source_clip_id: str
    target_kind: InteractionTarget
    context: DogInteractionContext
    outcome: DogInteractionOutcome
    context_start_ms: int
    context_end_ms: int
    outcome_start_ms: int
    outcome_end_ms: int
    context_event_ids: Tuple[str, ...]
    outcome_event_ids: Tuple[str, ...]
    context_observation_complete: bool
    outcome_observation_complete: bool
    reviewer_id: str
    reviewer_confidence: float
    abstention_reason: str | None = None

    def __post_init__(self) -> None:
        for name in ("assessment_id", "source_group_id", "source_clip_id", "reviewer_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.target_kind, InteractionTarget):
            raise ValueError("target_kind must be an InteractionTarget")
        if not isinstance(self.context, DogInteractionContext):
            raise ValueError("context must be a DogInteractionContext")
        if not isinstance(self.outcome, DogInteractionOutcome):
            raise ValueError("outcome must be a DogInteractionOutcome")

        intervals = (
            self.context_start_ms,
            self.context_end_ms,
            self.outcome_start_ms,
            self.outcome_end_ms,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in intervals):
            raise ValueError("context/outcome intervals must use integer milliseconds")
        if (
            self.context_start_ms < 0
            or self.context_end_ms <= self.context_start_ms
            or self.outcome_start_ms < self.context_end_ms
            or self.outcome_end_ms <= self.outcome_start_ms
        ):
            raise ValueError(
                "outcome interval must begin at or after the end of the context interval"
            )
        if not isinstance(self.context_observation_complete, bool):
            raise ValueError("context_observation_complete must be a boolean")
        if not isinstance(self.outcome_observation_complete, bool):
            raise ValueError("outcome_observation_complete must be a boolean")
        if (
            isinstance(self.reviewer_confidence, bool)
            or not isinstance(self.reviewer_confidence, (int, float))
            or not 0.0 <= self.reviewer_confidence <= 1.0
        ):
            raise ValueError("reviewer_confidence must be a finite number within [0, 1]")

        for name in ("context_event_ids", "outcome_event_ids"):
            values = getattr(self, name)
            if not isinstance(values, tuple):
                raise ValueError(f"{name} must be a tuple")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicate IDs")
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{name} must contain non-empty strings")

        if self.context is DogInteractionContext.UNCERTAIN or self.outcome is DogInteractionOutcome.UNCERTAIN:
            if not (self.abstention_reason and self.abstention_reason.strip()):
                raise ValueError("uncertain context/outcome requires an abstention_reason")
        if (
            not self.context_observation_complete
            and self.context is not DogInteractionContext.UNCERTAIN
        ):
            raise ValueError("an incomplete context window must be labelled uncertain")
        if (
            self.context in (DogInteractionContext.AGGRESSIVE, DogInteractionContext.PLAYFUL)
            and not self.context_event_ids
        ):
            raise ValueError("aggressive/playful context requires explicit context event IDs")
        if (
            self.outcome
            in (DogInteractionOutcome.ATTACK_OR_HARM, DogInteractionOutcome.PLAYFUL_CONTINUATION)
            and not self.outcome_event_ids
        ):
            raise ValueError("attack/play outcome requires explicit outcome event IDs")
        if (
            self.outcome
            in (
                DogInteractionOutcome.PLAYFUL_CONTINUATION,
                DogInteractionOutcome.NO_FURTHER_INTERACTION,
                DogInteractionOutcome.OTHER,
            )
            and not self.outcome_observation_complete
        ):
            raise ValueError(
                "a non-harm continuation label requires a complete outcome window; otherwise use uncertain"
            )


def validate_dog_interaction_evidence(
    assessment: DogInteractionAssessment,
    context_events: Iterable[DogBehaviorEvent],
    outcome_events: Iterable[DogBehaviorEvent],
) -> None:
    """Validate separately cited context-window and outcome-window evidence."""

    def validate_window(
        event_items: Iterable[DogBehaviorEvent],
        expected_ids: Tuple[str, ...],
        start_ms: int,
        end_ms: int,
        window_name: str,
    ) -> None:
        items = tuple(event_items)
        by_id = {event.event_id: event for event in items}
        if len(by_id) != len(items):
            raise ValueError(f"{window_name} event IDs must be unique")
        missing = set(expected_ids) - set(by_id)
        if missing:
            raise ValueError(f"{window_name} references unknown event IDs: {sorted(missing)}")
        for event_id in expected_ids:
            event = by_id[event_id]
            if event.source_group_id != assessment.source_group_id:
                raise ValueError(f"{window_name} event {event_id} belongs to a different source group")
            if event.source_clip_id != assessment.source_clip_id:
                raise ValueError(f"{window_name} event {event_id} belongs to a different source clip")
            if not (
                event.start_ms < end_ms
                and event.end_ms > start_ms
            ):
                raise ValueError(f"{window_name} event {event_id} falls outside its annotation window")
            if (
                assessment.target_kind is not InteractionTarget.UNKNOWN
                and event.target_kind not in (assessment.target_kind, InteractionTarget.UNKNOWN)
            ):
                raise ValueError(f"{window_name} event {event_id} has a conflicting interaction target")

    validate_window(
        context_events,
        assessment.context_event_ids,
        assessment.context_start_ms,
        assessment.context_end_ms,
        "context",
    )
    validate_window(
        outcome_events,
        assessment.outcome_event_ids,
        assessment.outcome_start_ms,
        assessment.outcome_end_ms,
        "outcome",
    )


def validate_dog_assessment_evidence(
    assessment: DogThreatAssessment,
    events: Iterable[DogBehaviorEvent],
) -> None:
    """Ensure assessment evidence exists and belongs to the same source window."""

    event_list = tuple(events)
    event_by_id = {event.event_id: event for event in event_list}
    if len(event_by_id) != len(event_list):
        raise ValueError("event IDs must be unique within an assessment window")
    missing = set(assessment.evidence_event_ids) - set(event_by_id)
    if missing:
        raise ValueError(f"assessment references unknown event IDs: {sorted(missing)}")

    for event_id in assessment.evidence_event_ids:
        event = event_by_id[event_id]
        if event.source_group_id != assessment.source_group_id:
            raise ValueError(f"event {event_id} belongs to a different source group")
        if event.source_clip_id != assessment.source_clip_id:
            raise ValueError(f"event {event_id} belongs to a different source clip")
        overlaps = (
            event.start_ms < assessment.observation_end_ms
            and event.end_ms > assessment.observation_start_ms
        )
        if not overlaps:
            raise ValueError(f"event {event_id} falls outside the assessment window")
        if (
            assessment.target_kind is not InteractionTarget.UNKNOWN
            and event.target_kind not in (assessment.target_kind, InteractionTarget.UNKNOWN)
        ):
            raise ValueError(f"event {event_id} has a conflicting interaction target")

    if assessment.state is DogThreatState.THREAT:
        evidence_types = {event_by_id[event_id].event_type for event_id in assessment.evidence_event_ids}
        if evidence_types and evidence_types.issubset(set(NON_STANDALONE_THREAT_CUES)):
            raise ValueError(
                "ambiguous contextual cues alone cannot support a threat assessment"
            )
