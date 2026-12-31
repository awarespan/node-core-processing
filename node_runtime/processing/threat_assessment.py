"""
AWARESPAN — Threat Assessment Engine.

Person and dog presence are observations, not threat decisions. The current visual
pipeline can raise a provisional review candidate for spatially associated visible
person/weapon boxes; it cannot establish possession, intent, aggression or dog threat.
"""
from dataclasses import dataclass
from typing import List, Optional, Set

from shared.config.settings import get_settings
from shared.logging.logger import get_logger
from shared.models.events import Detection

log = get_logger("node_runtime.threat_assessment")


@dataclass
class ThreatAssessment:
    tier: str  # "tier1" | "tier2" | "none"
    threat_level: str  # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW" | "NONE"
    labels: List[str]
    max_confidence: float
    is_weapon: bool
    reason: str = "unspecified"


class ThreatAssessor:
    """Assess observable evidence without treating presence alone as threatening."""

    WEAPON_LABEL_ALIASES = {
        "knife", "gun", "weapon", "pistol", "rifle", "firearm",
        "handgun", "dagger", "sword",
    }

    def __init__(
        self,
        tier1_labels: Optional[Set[str]] = None,
        tier2_labels: Optional[Set[str]] = None,
        min_confidence: Optional[float] = None,
    ):
        settings = get_settings()
        # Retained for compatibility with existing configuration; person/dog
        # presence no longer creates an incident tier.
        self.tier1_labels = {label.lower() for label in (tier1_labels or settings.tier1_labels)}
        configured_weapons = tier2_labels or settings.tier2_labels
        self.weapon_labels = {
            label.lower() for label in configured_weapons
            if label.lower() in self.WEAPON_LABEL_ALIASES
        }
        if not self.weapon_labels:
            self.weapon_labels = set(self.WEAPON_LABEL_ALIASES)
        self.min_confidence = (
            min_confidence if min_confidence is not None else settings.confidence_threshold
        )

    @staticmethod
    def _associated(person: Detection, weapon: Detection) -> bool:
        """A weapon centre inside a person box is a provisional association only."""
        px1, py1, px2, py2 = person.bbox
        wx1, wy1, wx2, wy2 = weapon.bbox
        if px2 <= px1 or py2 <= py1 or wx2 <= wx1 or wy2 <= wy1:
            return False
        centre_x = (wx1 + wx2) / 2
        centre_y = (wy1 + wy2) / 2
        return px1 <= centre_x <= px2 and py1 <= centre_y <= py2

    def evaluate(self, detections: List[Detection]) -> ThreatAssessment:
        observed = [
            detection for detection in detections
            if detection.confidence >= self.min_confidence
        ]
        weapons = [
            detection for detection in observed
            if detection.label.strip().lower() in self.weapon_labels
        ]
        people = [
            detection for detection in observed
            if detection.label.strip().lower() == "person"
        ]
        associated = [
            (person, weapon)
            for person in people
            for weapon in weapons
            if self._associated(person, weapon)
        ]

        if associated:
            labels = sorted({
                "person",
                *(weapon.label.strip().lower() for _, weapon in associated),
            })
            confidence = max(
                min(person.confidence, weapon.confidence)
                for person, weapon in associated
            )
            return ThreatAssessment(
                tier="tier2",
                threat_level="CRITICAL" if confidence >= 0.65 else "HIGH",
                labels=labels,
                max_confidence=confidence,
                is_weapon=True,
                reason="person_weapon_spatial_association",
            )

        labels = sorted({detection.label.strip().lower() for detection in observed})
        return ThreatAssessment(
            tier="none",
            threat_level="NONE",
            labels=labels,
            max_confidence=max((detection.confidence for detection in observed), default=0.0),
            is_weapon=bool(weapons),
            reason=(
                "weapon_without_person_association" if weapons
                else "presence_without_threat_evidence" if observed
                else "no_observation"
            ),
        )
