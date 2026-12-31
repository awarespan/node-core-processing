"""
AWARESPAN — Backend REST Sync & Offline SQLite Queue
Handles REST incident delivery, heartbeats, and durable offline incident persistence.

Project: AWARESPAN
Tagline: Awareness Without Boundaries.
Official problem statement: An AI-Powered Safety Device.
Contact: awarespan@bchbenjamin.in
"""

import json
import os
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import set_key, unset_key

from shared.config.settings import get_settings
from shared.logging.logger import get_logger
from shared.models.events import ThreatEvent

log = get_logger("node_runtime.backend_sync")


def build_threat_event(
    tier: str,
    labels: List[str],
    confidence: float,
    model: str = "",
    action: str = "alert",
    latency_ms: int = 0,
    frame_id: int = 0,
    source_id: str = "builtin",
    event_id: Optional[str] = None,
) -> ThreatEvent:
    """Build a standard ThreatEvent instance."""
    now_ms = int(time.time() * 1000)
    return ThreatEvent(
        event_id=event_id or f"evt-{now_ms}-{uuid.uuid4().hex[:6]}",
        ts_ms=now_ms,
        tier=tier,
        labels=labels,
        max_confidence=confidence,
        action=action,
        latency_ms=latency_ms,
        frame_id=frame_id,
        model=model,
        source_id=source_id,
    )


# ─── SQLite Offline Incident Queue ──────────────────────────────────────────

class IncidentQueue:
    """
    Durable offline queue backed by SQLite.
    Stores incidents when network / MQTT is down, and safely replays upon recovery.
    """

    def __init__(self, db_path: Optional[str] = None):
        settings = get_settings()
        self.db_path = db_path or settings.offline_queue_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS incident_queue (
                        id TEXT PRIMARY KEY,
                        event_json TEXT NOT NULL,
                        model TEXT NOT NULL,
                        attempts INTEGER DEFAULT 0,
                        created_at TEXT NOT NULL,
                        last_attempt_at TEXT,
                        status TEXT DEFAULT 'pending',
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    )
                """)
                columns = {row[1] for row in conn.execute("PRAGMA table_info(incident_queue)").fetchall()}
                if "metadata_json" not in columns:
                    conn.execute("ALTER TABLE incident_queue ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")
                conn.commit()
        except Exception as exc:
            log.error("Failed to initialize SQLite incident queue at %s: %s", self.db_path, exc)

    def enqueue(self, event: ThreatEvent, model: str = "", metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Durably store an incident before delivery; duplicate IDs remain idempotent."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO incident_queue
                        (id, event_json, model, attempts, created_at, status, metadata_json)
                    VALUES (?, ?, ?, 0, ?, 'pending', ?)
                    """,
                    (
                        event.event_id,
                        json.dumps(event.to_dict()),
                        model,
                        datetime.now(timezone.utc).isoformat(),
                        json.dumps(metadata or {}),
                    ),
                )
                # INSERT OR IGNORE may report zero changes for an event already queued.
                # That is still a successful persistence guarantee for this event ID.
                exists = conn.execute(
                    "SELECT 1 FROM incident_queue WHERE id = ?",
                    (event.event_id,),
                ).fetchone() is not None
                conn.commit()
            log.info("Incident %s persisted to offline storage (depth=%d)", event.event_id, self.depth)
            return exists
        except Exception as exc:
            log.error("Failed to persist incident %s: %s", event.event_id, exc)
            return False

    def dequeue_all(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Fetch pending queued items ordered by creation time."""
        items = []
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    SELECT id, event_json, model, attempts, metadata_json FROM incident_queue
                    WHERE status = 'pending'
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (limit,),
                )
                for row in cursor.fetchall():
                    try:
                        data = json.loads(row["event_json"])
                        event = ThreatEvent(
                            event_id=data["event_id"],
                            ts_ms=data["ts_ms"],
                            tier=data["tier"],
                            labels=data["labels"],
                            max_confidence=data["max_confidence"],
                            action=data["action"],
                            latency_ms=data.get("latency_ms", 0),
                            frame_id=data.get("frame_id", 0),
                            model=data.get("model", row["model"]),
                            source_id=data.get("source_id", "builtin"),
                        )
                        items.append({
                            "id": row["id"],
                            "event": event,
                            "model": row["model"],
                            "attempts": row["attempts"],
                            "metadata": json.loads(row["metadata_json"] or "{}"),
                        })
                    except Exception as err:
                        log.warning("Corrupt event in queue (id=%s): %s", row["id"], err)
        except Exception as exc:
            log.warning("Failed to dequeue from incident queue: %s", exc)
        return items

    get_pending = dequeue_all

    def mark_success(self, event_id: str) -> None:
        """Remove successfully delivered incident from queue."""
        try:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM incident_queue WHERE id = ?", (event_id,))
                conn.commit()
            log.debug("Queue item %s delivered and purged", event_id)
        except Exception as exc:
            log.warning("Failed to remove delivered item %s: %s", event_id, exc)

    def mark_failure(self, event_id: str) -> None:
        """Increment attempt count and update last attempted timestamp."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    UPDATE incident_queue
                    SET attempts = attempts + 1, last_attempt_at = ?
                    WHERE id = ?
                    """,
                    (datetime.now(timezone.utc).isoformat(), event_id),
                )
                conn.commit()
        except Exception as exc:
            log.warning("Failed to mark failure for item %s: %s", event_id, exc)

    def purge_old(self, max_age_hours: int = 48, max_attempts: int = 25) -> int:
        """Purge obsolete or permanently failing queue entries."""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    DELETE FROM incident_queue
                    WHERE attempts >= ?
                    """,
                    (max_attempts,),
                )
                deleted = cursor.rowcount
                conn.commit()
                return deleted
        except Exception:
            return 0

    @property
    def depth(self) -> int:
        """Count pending queued items."""
        try:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT COUNT(*) FROM incident_queue WHERE status = 'pending'")
                row = cursor.fetchone()
                return row[0] if row else 0
        except Exception:
            return 0


# ─── REST Backend Sync ───────────────────────────────────────────────────────

class BackendSync:
    """REST synchronization with AWARESPAN central API."""

    def __init__(self, api_url: Optional[str] = None, provisioning_token: Optional[str] = None,
                 auto_enroll: bool = True):
        self.settings = get_settings()
        self.api_url = (api_url or self.settings.backend_api_url).rstrip("/")
        self.provisioning_token = (provisioning_token if provisioning_token is not None
                                   else self.settings.enrollment_token)
        self.last_enrollment_error = ""
        # An already provisioned node must never re-enrol at startup. Its own
        # backend-issued credential is sufficient for all routine requests.
        if auto_enroll and not (self.settings.node_id and self.settings.device_secret):
            self._enroll_with_backend()
        self.node_id = self.settings.node_id
        self.device_secret = self.settings.device_secret
        self.ready = bool(self.node_id and self.device_secret)
        self.last_sync_error = ""

        self.headers = {
            "Content-Type": "application/json",
            "User-Agent": "AWARESPAN-Edge-Node/2.0",
        }
        if self.ready:
            self.headers["X-Node-Id"] = self.node_id
            self.headers["X-Device-Secret"] = self.device_secret

    def _enroll_with_backend(self) -> bool:
        """Obtain the public node ID, display name and per-node secret from the backend."""
        if not self.api_url:
            self.last_enrollment_error = "BACKEND_API_URL is missing"
            log.warning("First-time node enrollment skipped: %s", self.last_enrollment_error)
            return False

        state_dir = Path(self.settings.state_dir).expanduser()
        try:
            state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(state_dir, 0o700)
            installation_file = state_dir / "installation_id"
            installation_id = ""
            if installation_file.is_file():
                candidate = installation_file.read_text().strip()
                try:
                    installation_id = str(uuid.UUID(candidate))
                except (ValueError, AttributeError):
                    installation_id = ""
            if not installation_id:
                installation_id = str(uuid.uuid4())
                installation_file.write_text(installation_id + "\n")
                os.chmod(installation_file, 0o600)
            if not self.provisioning_token:
                self.last_enrollment_error = "PI_ENROLLMENT_TOKEN is missing"
                log.warning(
                    "Node provisioning is pending. installationId=%s; ask an authenticated ADMIN/OPERATOR "
                    "to issue a one-time token bound to this installation ID.", installation_id)
                return False
            response = requests.post(
                f"{self.api_url}/api/v1/nodes/enroll",
                json={"installationId": installation_id},
                headers={"Content-Type": "application/json", "X-Node-Provisioning-Token": self.provisioning_token},
                timeout=10,
            )
            if response.status_code != 200:
                self.last_enrollment_error = f"HTTP {response.status_code}: {response.text[:200]}"
                log.error("Backend node enrollment failed (%s); retaining any locally provisioned identity",
                          self.last_enrollment_error)
                return False
            data = response.json()
            node_id = str(data.get("nodeId") or "").strip()
            device_secret = str(data.get("deviceSecret") or "").strip()
            if not node_id or not device_secret:
                self.last_enrollment_error = "Backend enrollment response omitted nodeId or deviceSecret"
                log.error("%s; retaining any locally provisioned identity", self.last_enrollment_error)
                return False

            self.settings.node_id = node_id
            self.settings.device_secret = device_secret
            self.settings.mqtt_client_id = node_id
            os.environ["PI_NODE_ID"] = node_id
            os.environ["PI_DEVICE_SECRET"] = device_secret
            os.environ["MQTT_CLIENT_ID"] = node_id
            env_file = self.settings.env_file_path
            if env_file and Path(env_file).is_file():
                set_key(str(env_file), "PI_NODE_ID", node_id)
                set_key(str(env_file), "PI_DEVICE_SECRET", device_secret)
                set_key(str(env_file), "MQTT_CLIENT_ID", node_id)
                unset_key(str(env_file), "PI_ENROLLMENT_TOKEN")
                os.chmod(env_file, 0o600)
            os.environ.pop("PI_ENROLLMENT_TOKEN", None)
            self.settings.enrollment_token = ""
            self.provisioning_token = ""
            self.last_enrollment_error = ""
            log.info("Node enrolled successfully; backend assigned identity %s", node_id)
            return True
        except Exception as exc:
            self.last_enrollment_error = f"{type(exc).__name__}: {exc}"
            log.error("Backend node enrollment failed: %s; retaining any locally provisioned identity",
                      self.last_enrollment_error)
            return False

    def _build_incident_payload(self, event: ThreatEvent, model: str = "",
                                deterrence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        labels = {str(label).lower() for label in event.labels}
        if labels & {"gun", "knife", "weapon", "pistol", "rifle"}:
            threat_type, detection_domain = "WEAPON", "WEAPON"
        elif labels & {"dog", "cat", "horse", "cow", "sheep", "animal"}:
            threat_type, detection_domain = "ANIMAL", "ANIMAL"
        elif labels & {"car", "motorcycle", "bus", "truck", "train", "vehicle"}:
            threat_type, detection_domain = "VEHICLE", None
        elif "person" in labels:
            threat_type, detection_domain = "SUSPICIOUS_BEHAVIOR", "VIOLENCE"
        else:
            threat_type, detection_domain = "UNKNOWN", "UNKNOWN"
        detection_time = datetime.fromtimestamp(event.ts_ms / 1000.0, timezone.utc).isoformat()
        threat_desc = (
            f"Detected {', '.join(event.labels)} ({event.max_confidence * 100:.1f}%)"
            if event.labels else "Threat detected"
        )
        if event.source_id == "telegram_bot_test":
            threat_desc = "TEST — submitted through the Telegram bot; not a live sensor event. " + threat_desc
        return {
            "incidentId": event.event_id,
            "idempotencyKey": event.event_id,
            "nodeId": self.node_id,
            "threatType": threat_type,
            "threatSeverity": "HIGH" if event.tier in ("tier1", "tier2", "critical", "high") else "MEDIUM",
            "threatDescription": threat_desc,
            "confidence": float(event.max_confidence),
            "detections": [{"label": str(label).lower(), "confidence": float(event.max_confidence)} for label in event.labels],
            "detectionTime": detection_time,
            "tier": 1 if event.tier in ("tier1", "critical") else 2,
            "modelVersion": model or event.model,
            "detectionDomain": detection_domain,
            "deterrence": deterrence or {},
        }

    def send_incident(self, event: ThreatEvent, model: str = "", deterrence: Optional[Dict[str, Any]] = None) -> bool:
        """Transmit incident metadata to backend REST endpoint /api/v1/incidents."""
        if not self.api_url or not self.ready:
            log.debug("Backend unavailable or node not enrolled; skipping REST incident sync.")
            return False
        payload = self._build_incident_payload(event, model=model, deterrence=deterrence)
        try:
            response = requests.post(
                f"{self.api_url}/api/v1/incidents", json=payload, headers=self.headers, timeout=5
            )
            if response.status_code in (200, 201):
                log.info("Incident %s synced via REST API (status %d)", event.event_id, response.status_code)
                return True
            log.warning("REST incident sync failed (status %d): %s", response.status_code, response.text[:200])
            return False
        except Exception as exc:
            log.debug("REST incident sync exception (offline): %s", exc)
            return False

    def send_incident_with_evidence(self, event: ThreatEvent, image_bytes: bytes,
                                    model: str = "", mime_type: str = "image/jpeg") -> bool:
        """Atomically submit an incident and its annotated image in one multipart request."""
        if not self.api_url:
            self.last_sync_error = "BACKEND_API_URL is not configured"
            log.error("Cannot forward Telegram test incident %s: %s", event.event_id, self.last_sync_error)
            return False
        if not self.ready:
            self.last_sync_error = "node identity/device credential is missing; enroll this node first"
            log.error("Cannot forward Telegram test incident %s: %s", event.event_id, self.last_sync_error)
            return False
        if not image_bytes:
            self.last_sync_error = "annotated image is empty"
            log.error("Cannot forward Telegram test incident %s: %s", event.event_id, self.last_sync_error)
            return False
        if len(image_bytes) > 10 * 1024 * 1024:
            self.last_sync_error = "annotated image exceeds the 10 MB backend limit"
            log.warning("Incident %s image exceeds 10 MB; refusing multipart submission", event.event_id)
            return False
        payload = self._build_incident_payload(event, model=model)
        headers = dict(self.headers)
        headers.pop("Content-Type", None)
        try:
            self.last_sync_error = ""
            response = requests.post(
                f"{self.api_url}/api/v1/incidents/with-evidence",
                files={
                    "payload": (None, json.dumps(payload), "application/json"),
                    "file": ("annotated.jpg", image_bytes, mime_type),
                },
                headers=headers,
                timeout=20,
            )
            if response.status_code in (200, 201):
                log.info("Incident %s and annotated evidence synced atomically", event.event_id)
                return True
            self.last_sync_error = f"backend returned HTTP {response.status_code}: {response.text[:240]}"
            log.error("Incident/evidence submission failed for %s: %s", event.event_id, self.last_sync_error)
            return False
        except Exception as exc:
            self.last_sync_error = f"request error: {type(exc).__name__}: {exc}"
            log.error("Incident/evidence submission failed for %s: %s", event.event_id, self.last_sync_error)
            return False

    def upload_evidence(self, incident_id: str, image_bytes: bytes, mime_type: str = "image/jpeg") -> bool:
        """Upload annotated image evidence for an already-ingested incident."""
        if not self.api_url or not self.ready or not incident_id or not image_bytes:
            return False
        if len(image_bytes) > 10 * 1024 * 1024:
            log.warning("Evidence upload skipped for %s: image exceeds 10 MB", incident_id)
            return False
        headers = dict(self.headers)
        headers.pop("Content-Type", None)  # requests must set the multipart boundary.
        try:
            response = requests.post(
                f"{self.api_url}/api/v1/evidence/{incident_id}/image",
                files={"file": ("annotated.jpg", image_bytes, mime_type)},
                headers=headers,
                timeout=15,
            )
            if response.status_code in (200, 201):
                log.info("Uploaded annotated image evidence for incident %s", incident_id)
                return True
            log.warning("Evidence upload failed for incident %s (HTTP %d): %s", incident_id, response.status_code, response.text[:200])
            return False
        except Exception as exc:
            log.warning("Evidence upload failed for incident %s: %s", incident_id, exc)
            return False

    def send_heartbeat(self, extra: Optional[Dict[str, Any]] = None) -> bool:
        """Transmit heartbeat to backend REST endpoint /api/v1/nodes/{nodeId}/heartbeat."""
        if not self.api_url or not self.ready:
            return False
        url = f"{self.api_url}/api/v1/nodes/{self.node_id}/heartbeat"
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "nodeId": self.node_id,
            "status": "ONLINE",
            "timestamp": now_iso,
            **(extra or {}),
        }
        try:
            res = requests.post(url, json=payload, headers=self.headers, timeout=4)
            if res.status_code in (200, 201):
                log.debug("Heartbeat transmitted successfully for %s", self.node_id)
                return True
            log.warning("Heartbeat transmission failed (%d): %s", res.status_code, res.text[:200])
            return False
        except Exception as exc:
            log.debug("Heartbeat transmission exception: %s", exc)
            return False

    def get_pending_commands(self) -> List[Dict[str, Any]]:
        """Fetch pending commands from central backend."""
        if not self.api_url or not self.ready:
            return []
        url = f"{self.api_url}/api/v1/commands/pending/{self.node_id}"
        try:
            res = requests.get(url, headers=self.headers, timeout=4)
            if res.status_code == 200:
                data = res.json()
                return data if isinstance(data, list) else []
            return []
        except Exception as exc:
            log.debug("Get pending commands exception: %s", exc)
            return []

    def acknowledge_command(self, command_id: str) -> bool:
        """Acknowledge completed command to central backend."""
        if not self.api_url or not self.ready:
            return False
        url = f"{self.api_url}/api/v1/commands/{command_id}/acknowledge"
        try:
            res = requests.post(url, headers=self.headers, timeout=4)
            return res.status_code in (200, 204)
        except Exception:
            return False

    def report_media_result(self, media_id: str, result: Dict[str, Any]) -> bool:
        """Report inference / processing results for test media job."""
        if not self.api_url or not self.ready:
            return False
        url = f"{self.api_url}/api/v1/media/{media_id}/result"
        try:
            res = requests.post(url, json=result, headers=self.headers, timeout=5)
            return res.status_code == 200
        except Exception as exc:
            log.debug("Report media result exception: %s", exc)
            return False
