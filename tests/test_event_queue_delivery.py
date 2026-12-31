from pathlib import Path

from node_runtime.communications.backend_sync import IncidentQueue
from node_runtime.communications.event_queue import EventQueueManager
from shared.models.events import ThreatEvent


def make_event(event_id: str) -> ThreatEvent:
    return ThreatEvent(
        event_id=event_id,
        ts_ms=1730000000000,
        tier="tier2",
        labels=["person", "knife"],
        max_confidence=0.8,
        action="review_candidate",
    )


def test_incident_is_persisted_before_network_delivery_and_replayed(tmp_path: Path):
    queue = IncidentQueue(db_path=str(tmp_path / "queue.sqlite3"))
    manager = EventQueueManager()
    manager.queue = queue

    class OfflineBackend:
        def send_incident(self, event, **kwargs):
            assert queue.depth == 1
            return False

    manager.backend = OfflineBackend()
    manager.enqueue_event(
        tier="tier2",
        labels=["person", "knife"],
        confidence=0.8,
        event_id="durable-event",
    )
    assert queue.depth == 1
    assert queue.dequeue_all()[0]["attempts"] == 1

    class OnlineBackend:
        def send_incident(self, event, **kwargs):
            assert queue.depth == 1
            assert event.event_id == "durable-event"
            return True

    manager.backend = OnlineBackend()
    manager._replay_offline_queue()
    assert queue.depth == 0


def test_duplicate_queue_insert_does_not_reset_retry_state(tmp_path: Path):
    queue = IncidentQueue(db_path=str(tmp_path / "queue.sqlite3"))
    event = make_event("same-id")

    assert queue.enqueue(event, model="model-a") is True
    queue.mark_failure(event.event_id)
    assert queue.enqueue(make_event("same-id"), model="model-a") is True

    queued = queue.dequeue_all()
    assert len(queued) == 1
    assert queued[0]["id"] == "same-id"
    assert queued[0]["attempts"] == 1


def test_delivery_is_postponed_when_persistence_fails():
    manager = EventQueueManager()

    class BrokenQueue:
        depth = 0

        def enqueue(self, event, **kwargs):
            return False

    class MustNotSend:
        calls = 0

        def send_incident(self, event, **kwargs):
            self.calls += 1
            return True

    manager.queue = BrokenQueue()
    manager.backend = MustNotSend()
    manager.enqueue_event(
        tier="tier2",
        labels=["person", "knife"],
        confidence=0.8,
        event_id="not-persisted",
    )
    assert manager.backend.calls == 0
