"""
AWARESPAN — Threat Assessment Engine
Evaluates detection results into Tier 1 (nuisance/animal) vs Tier 2 (weapons/violent threat).

Project: AWARESPAN
Tagline: Awareness Without Boundaries.
Official problem statement: An AI-Powered Safety Device.
Contact: awarespan@bchbenjamin.in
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
    """Assess observable evidence without treating presence as threatening behaviour."""

    WEAPONS = {"knife", "gun", "weapon", "pistol", "rifle"}

    @staticmethod
    def _associated(person: Detection, weapon: Detection) -> bool:
        """A weapon centre inside the person's box is a provisional visual association."""
        px1, py1, px2, py2 = person.bbox
        wx1, wy1, wx2, wy2 = weapon.bbox
        if px2 <= px1 or py2 <= py1 or wx2 <= wx1 or wy2 <= wy1:
            return False
        x, y = (wx1 + wx2) / 2, (wy1 + wy2) / 2
        return px1 <= x <= px2 and py1 <= y <= py2

    def __init__(
        self,
        tier1_labels: Optional[Set[str]] = None,
        tier2_labels: Optional[Set[str]] = None,
        min_confidence: Optional[float] = None,
    ):
        settings = get_settings()
        self.tier1_labels = {l.lower() for l in (tier1_labels or settings.tier1_labels)}
        self.tier2_labels = {l.lower() for l in (tier2_labels or settings.tier2_labels)}
        self.min_confidence = min_confidence if min_confidence is not None else settings.confidence_threshold

    def evaluate(self, detections: List[Detection]) -> ThreatAssessment:
        """
        Evaluate spatially associated person and weapon evidence.
        """
        weapon_hits = [
            d for d in detections
            if d.confidence >= self.min_confidence and d.label.lower() in self.WEAPONS
        ]
        people = [
            d for d in detections
            if d.confidence >= self.min_confidence and d.label.lower() == "person"
        ]
        associated = [(p, w) for p in people for w in weapon_hits if self._associated(p, w)]
        if associated:
            labels = sorted({"person", *(w.label.lower() for _, w in associated)})
            max_conf = max(min(p.confidence, w.confidence) for p, w in associated)
            threat_level = "CRITICAL" if max_conf >= 0.65 else "HIGH"
            return ThreatAssessment(
                tier="tier2",
                threat_level=threat_level,
                labels=labels,
                max_confidence=max_conf,
                is_weapon=True,
                reason="person_weapon_spatial_association",
            )
        observed = [d for d in detections if d.confidence >= self.min_confidence]
        return ThreatAssessment(
            tier="none",
            threat_level="NONE",
            labels=sorted({d.label.lower() for d in observed}),
            max_confidence=max((d.confidence for d in observed), default=0.0),
            is_weapon=bool(weapon_hits),
            reason="weapon_without_person_association" if weapon_hits else
                   "presence_without_threat_evidence" if observed else "no_observation",
        )
