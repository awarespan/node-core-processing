"""
Unit tests for AWARESPAN Node Runtime processing and offline queue.
"""

import tempfile
from pathlib import Path
from shared.models.events import Detection, ThreatEvent
from node_runtime.processing.threat_assessment import ThreatAssessor
from node_runtime.processing.response_selector import ResponseSelector
from node_runtime.communications.backend_sync import IncidentQueue


def test_threat_assessor_tier2_priority():
    assessor = ThreatAssessor(
        tier1_labels={"person", "dog"},
        tier2_labels={"knife", "gun"},
        min_confidence=0.4,
    )
    # Dog presence plus an unassociated visible knife are observations, not a threat verdict.
    detections = [
        Detection(label="dog", confidence=0.85, bbox=(10, 10, 50, 50)),
        Detection(label="knife", confidence=0.75, bbox=(100, 100, 150, 150)),
    ]
    assessment = assessor.evaluate(detections)
    assert assessment.tier == "none"
    assert "knife" in assessment.labels
    assert "dog" in assessment.labels
    assert assessment.is_weapon is True
    assert assessment.reason == "weapon_without_person_association"


def test_threat_assessor_tier1():
    assessor = ThreatAssessor(
        tier1_labels={"person", "dog"},
        tier2_labels={"knife", "gun"},
        min_confidence=0.4,
    )
    detections = [
        Detection(label="dog", confidence=0.75, bbox=(10, 10, 50, 50)),
    ]
    assessment = assessor.evaluate(detections)
    assert assessment.tier == "none"
    assert "dog" in assessment.labels
    assert assessment.is_weapon is False
    assert assessment.reason == "presence_without_threat_evidence"


def test_threat_assessor_low_confidence():
    assessor = ThreatAssessor(min_confidence=0.5)
    detections = [
        Detection(label="gun", confidence=0.35, bbox=(10, 10, 50, 50)),
    ]
    assessment = assessor.evaluate(detections)
    assert assessment.tier == "none"


def test_response_selector():
    selector = ResponseSelector(siren_enabled=True)
    assessor = ThreatAssessor()
    # A provisional person/weapon association is sent for review only.
    assessment = assessor.evaluate([
        Detection(label="person", confidence=0.85, bbox=(100, 100, 250, 300)),
        Detection(label="gun", confidence=0.8, bbox=(140, 170, 150, 190)),
    ])
    actions = selector.select_response(assessment)
    assert actions["alert_backend"] is True
    assert actions["alert_telegram"] is True
    assert actions["siren"] is False
    assert actions["strobe"] is False
    assert actions["escalate_emergency"] is False


def test_response_selector_defaults_to_no_audio():
    from node_runtime.processing.threat_assessment import ThreatAssessment
    selector = ResponseSelector()
    tier2 = ThreatAssessment("tier2", "CRITICAL", ["gun"], 0.91, True)
    person = ThreatAssessment("tier1", "LOW", ["person"], 0.82, False)
    dog = ThreatAssessment("tier1", "LOW", ["dog"], 0.79, False)
    assert selector.select_response(tier2)["siren"] is False
    assert selector.select_response(person)["siren"] is False
    assert selector.select_response(dog)["siren"] is False


def test_sqlite_incident_queue():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = str(Path(tmp_dir) / "test_queue.db")
        q = IncidentQueue(db_path=db_path)
        assert q.depth == 0

        evt = ThreatEvent(
            event_id="evt-test-1",
            ts_ms=1000,
            tier="tier2",
            labels=["knife"],
            max_confidence=0.8,
            action="alert",
        )
        q.enqueue(evt, model="yolov8n.pt")
        assert q.depth == 1

        items = q.dequeue_all()
        assert len(items) == 1
        assert items[0]["id"] == "evt-test-1"
        assert items[0]["event"].tier == "tier2"

        q.mark_success("evt-test-1")
        assert q.depth == 0


def test_backend_sync_headers_and_endpoints(monkeypatch):
    from unittest.mock import MagicMock
    import requests
    from node_runtime.communications.backend_sync import BackendSync, build_threat_event

    mock_post = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 201
    mock_post.return_value = mock_resp
    monkeypatch.setattr(requests, "post", mock_post)

    sync = BackendSync(api_url="https://api.awarespan.example.com", provisioning_token="test-token", auto_enroll=False)
    sync.node_id = "node-test-01"
    sync.device_secret = "test-device-secret"
    sync.ready = True
    sync.headers.update({"X-Node-Id": sync.node_id, "X-Device-Secret": sync.device_secret})
    assert "X-API-Key" not in sync.headers  # Global key is enrollment-only.
    assert sync.headers["X-Node-Id"] == sync.node_id
    assert sync.headers["X-Device-Secret"] == sync.device_secret

    # Test send_heartbeat
    ok_hb = sync.send_heartbeat({"batteryLevel": 95})
    assert ok_hb is True
    hb_call = mock_post.call_args_list[0]
    assert hb_call[0][0] == f"https://api.awarespan.example.com/api/v1/nodes/{sync.node_id}/heartbeat"
    hb_payload = hb_call[1]["json"]
    assert hb_payload["nodeId"] == sync.node_id
    assert hb_payload["status"] == "ONLINE"
    assert "T" in hb_payload["timestamp"]  # ISO-8601 string
    assert hb_payload["batteryLevel"] == 95

    # Test send_incident
    evt = build_threat_event(tier="tier1", labels=["WEAPON"], confidence=0.92, model="yolov8n")
    ok_inc = sync.send_incident(evt)
    assert ok_inc is True
    inc_call = mock_post.call_args_list[1]
    assert inc_call[0][0] == "https://api.awarespan.example.com/api/v1/incidents"
    inc_payload = inc_call[1]["json"]
    assert inc_payload["incidentId"] == evt.event_id
    assert inc_payload["nodeId"] == sync.node_id
    assert inc_payload["threatType"] == "WEAPON"
    assert inc_payload["threatSeverity"] == "HIGH"
    assert "T" in inc_payload["detectionTime"]  # ISO-8601 string



def test_presence_audio_targets_person_but_never_dogs():
    from node_runtime.processing.threat_assessment import ThreatAssessment
    selector = ResponseSelector(
        siren_enabled=True,
        presence_deterrence_enabled=True,
        presence_deterrence_labels={"person", "dog"},
    )
    person = ThreatAssessment("tier1", "LOW", ["person"], 0.82, False)
    dog = ThreatAssessment("tier1", "LOW", ["dog"], 0.79, False)
    cat = ThreatAssessment("tier1", "LOW", ["cat"], 0.79, False)
    assert selector.select_response(person)["siren"] is True
    assert selector.select_response(dog)["siren"] is False
    assert selector.select_response(cat)["siren"] is False


def test_presence_deterrence_respects_disabled_policy():
    from node_runtime.processing.threat_assessment import ThreatAssessment
    selector = ResponseSelector(
        siren_enabled=True,
        presence_deterrence_enabled=False,
        presence_deterrence_labels={"person", "dog"},
    )
    person = ThreatAssessment("tier1", "LOW", ["person"], 0.82, False)
    assert selector.select_response(person)["siren"] is False


def test_build_threat_event_preserves_supplied_event_id():
    from node_runtime.communications.backend_sync import build_threat_event
    event = build_threat_event(
        tier="tier1", labels=["dog"], confidence=0.88,
        action="speaker_warning", event_id="evt-shared-123",
    )
    assert event.event_id == "evt-shared-123"


def test_frame_message_includes_detections_and_assessment_reason():
    import json
    import numpy as np

    from node_runtime.main import RuntimeCore

    runtime = RuntimeCore.__new__(RuntimeCore)
    runtime.current_fps = 7
    detection = Detection(label="dog", confidence=0.88, bbox=(1, 2, 30, 40))
    payload = json.loads(runtime._build_frame_message(
        np.zeros((48, 48, 3), dtype=np.uint8),
        latency_ms=12,
        frame_id=9,
        source_id="upload-test",
        ts_ms=1234,
        detections=[detection],
        assessment_reason="presence_without_threat_evidence",
    ))

    assert payload["dog_count"] == 1
    assert payload["detections"] == [{"label": "dog", "confidence": 0.88, "bbox": [1, 2, 30, 40]}]
    assert payload["assessment_reason"] == "presence_without_threat_evidence"
