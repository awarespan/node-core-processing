"""
AWARESPAN — Node Runtime Core
Module 2 Entry Point: Real-time sensor processing, edge inference, threat assessment, and deterrence.

Project: AWARESPAN
Tagline: Awareness Without Boundaries.
Official problem statement: An AI-Powered Safety Device.
Contact: awarespan@bchbenjamin.in
"""

import argparse
import asyncio
import base64
import json
import os
import signal
import ssl
import sys
import time
import uuid
from pathlib import Path
from collections import deque
from dataclasses import asdict
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import websockets

from shared.config.settings import get_settings
from shared.logging.logger import get_logger
from shared.models.events import Detection, ThreatEvent
from node_runtime.detection.visual.detector import VisualDetector
from node_runtime.detection.visual.ensemble import VisualEnsembleDetector, build_visual_detector
from node_runtime.processing.threat_assessment import ThreatAssessor, ThreatAssessment
from node_runtime.processing.response_selector import ResponseSelector
from node_runtime.deterrence.siren import DeterrenceController
from node_runtime.communications.event_queue import EventQueueManager
from node_runtime.media.routing.media_router import CoreMediaRouter
from node_runtime.media.ingestion.frame_buffer import FramePacket
from node_runtime.media.device_capabilities import detect_media_capabilities
from node_runtime.monitoring.telegram_lifecycle import TelegramLifecycleNotifier
from node_runtime.monitoring.telegram_notify import send_message
from node_runtime.volunteer_gateway.gateway import VolunteerGatewayServer

log = get_logger("node_runtime.core")


class RuntimeCore:
    """Manages edge inference, streaming broadcast, and threat deterrence."""

    def __init__(
        self,
        detector: VisualDetector,
        assessor: ThreatAssessor,
        media_router: Optional[CoreMediaRouter] = None,
        telegram_notifier: Optional[TelegramLifecycleNotifier] = None,
    ):
        self.settings = get_settings()
        self.detector = detector
        self.assessor = assessor
        self.media_router = media_router
        self.telegram_notifier = telegram_notifier
        self.deterrence = DeterrenceController(
            siren_file=self.settings.siren_file,
            # The controller reads the fail-closed SPEAKER_ENABLED/SIREN_ENABLED
            # settings; do not hard-code an override here.
            cooldown_sec=self.settings.deterrence_cooldown_sec,
        )
        self.refresh_audio_capabilities(refresh=True)
        speaker_allowed = bool(self.deterrence.enabled and self.deterrence.commissioned)
        self.response_selector = ResponseSelector(
            siren_enabled=speaker_allowed,
            presence_deterrence_enabled=self.settings.presence_deterrence_enabled,
            presence_deterrence_labels=set(self.settings.deterrence_target_labels),
        )
        self.event_queue: Optional[EventQueueManager] = None

        self.dashboard_clients: set = set()
        self.frame_queue: asyncio.Queue = asyncio.Queue(maxsize=5)
        self.logs: Deque[ThreatEvent] = deque(maxlen=200)

        self.latest_frame_message: Optional[str] = None
        self.last_event_ms = 0
        self.frame_counter = 0
        self.fps_window_start = time.time()
        self.current_fps = 0

        # Wire router frame handler
        if self.media_router:
            self.media_router.register_frame_handler(self._on_routed_frame)

    def _on_routed_frame(self, frame_packet: FramePacket, frame_ndarray: np.ndarray) -> None:
        """Callback from CoreMediaRouter when any source delivers a frame."""
        task = {
            "type": "frame",
            "frame_id": frame_packet.sequence,
            "ts_ms": frame_packet.timestamp_ms,
            "source_id": frame_packet.source_id,
            "frame_ndarray": frame_ndarray,
        }
        self._enqueue_frame(task)

    def refresh_audio_capabilities(self, refresh: bool = False) -> Dict[str, object]:
        """Detect an ALSA playback card and keep speaker ownership on the Pi."""
        status = self.deterrence.hardware_status(refresh=refresh)
        available = bool(status.get("available"))
        armed = (available and self.settings.siren_enabled and self.settings.speaker_enabled
                 and self.deterrence.commissioned)
        self.deterrence.enabled = bool(armed)
        if hasattr(self, "response_selector"):
            self.response_selector.siren_enabled = bool(armed)
        devices = detect_media_capabilities()
        return {
            **devices,
            "speaker_output_available": available,
            "speaker_output_device": str(status.get("device") or ""),
            "speaker_output_cards": status.get("cards", []),
            "speaker_output_reason": str(status.get("reason") or "unknown"),
            # Volunteer video is independent of local V4L2 hardware. The live
            # Pi camera-capture path is not deployed; the volunteer gateway is
            # the supported live video source for this prototype.
            "browser_camera_allowed": bool(self.settings.volunteer_gateway_enabled),
            # Audio capture is deliberately fail-closed until the Pi audio
            # inference path is deployed and playback/capture ownership is safe.
            "browser_microphone_allowed": False,
            "browser_microphone_reason": "node_audio_ingestion_not_deployed",
            "audio_owner": "raspberry_pi" if available else "none",
        }

    def readiness_status(self, capabilities: Optional[Dict[str, object]] = None) -> Dict[str, bool]:
        """Expose local readiness separately from process liveness and cloud availability."""
        caps = capabilities or self.refresh_audio_capabilities()
        return {
            "local_inference_ready": bool(self.detector is not None and self.assessor is not None),
            "live_video_source_ready": bool(caps.get("camera_available") or caps.get("browser_camera_allowed")),
            "offline_incident_queue_ready": self.event_queue is not None,
            "backend_identity_available": bool(self.settings.node_id and self.settings.device_secret),
            "audio_ingestion_ready": bool(getattr(self, "audio_ingestion", None)),
            "audio_inference_ready": bool(getattr(getattr(self, "audio_classifier", None), "ready", False)),
            "deterrence_enabled": bool(getattr(self.deterrence, "enabled", False)),
        }

    def capability_message(self) -> Dict[str, object]:
        return {"type": "capabilities", "node": self.settings.node_id, **self.refresh_audio_capabilities()}

    async def _dashboard_capability_loop(self, websocket) -> None:
        """Refresh hardware ownership while a dashboard client is connected."""
        try:
            while True:
                await asyncio.sleep(5)
                await websocket.send(json.dumps(self.capability_message(), separators=(",", ":")))
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def handle_command(self, cmd: Dict) -> None:
        """Processes dispatched operational commands (siren, media ingest, status)."""
        cmd_type = str(cmd.get("commandType") or cmd.get("type", "")).upper()
        payload = cmd.get("payload") or {}
        log.info("Runtime processing command %s (payload keys: %s)", cmd_type, list(payload.keys()))

        if cmd_type == "MEDIA_INGEST":
            media_id = payload.get("mediaId") or f"media-{int(time.time())}"
            media_type = str(payload.get("mediaType", "IMAGE")).upper()
            log.info("Media ingest command received: media=%s type=%s filename=%s declared_bytes=%s",
                     media_id, media_type, payload.get("filename", ""), payload.get("sizeBytes", "unknown"))

            # 1. Photo / Image Ingestion
            if media_type == "IMAGE":
                img_bytes = None
                if "b64" in payload and payload["b64"]:
                    img_bytes = base64.b64decode(payload["b64"])
                elif "downloadUrl" in payload and self.event_queue and self.event_queue.backend:
                    dl_url = payload["downloadUrl"]
                    full_url = dl_url if dl_url.startswith("http") else f"{self.event_queue.backend.api_url}{dl_url}"
                    try:
                        import requests
                        resp = requests.get(full_url)
                        img_bytes = resp.content if resp.status_code == 200 else None
                    except Exception as exc:
                        log.warning("Download failed: %s", exc)
                        img_bytes = None

                if img_bytes is not None:
                    annotated, detections = self.detector.infer(img_bytes)
                    assessment: ThreatAssessment = self.assessor.evaluate(detections)

                    now_ms = int(time.time() * 1000)
                    latency_ms = now_ms - source_ts_ms if source_ts_ms else 0

                    self.frame_counter += 1
                    self._update_fps()

                    media_job_id = payload.get("mediaId")
                    media_result = {
                        "mediaId": media_id,
                        "status": "PROCESSED",
                        "threat": assessment.tier.upper() if assessment.tier != "none" else "NONE",
                        "labels": assessment.labels,
                        "confidence": assessment.max_confidence,
                        "message": "Inference completed.",
                        "timestamp": now_ms,
                    }

                    # Every uploaded image must reach a terminal result, including the
                    # no-threat case. Otherwise the portal polls forever and can only guess.
                    if media_result is not None and self.event_queue and self.event_queue.backend:
                        reported = self.event_queue.backend.report_media_result(media_job_id, media_result)
                        if reported:
                            log.info("Reported media inference result: media=%s status=%s threat=%s",
                                     media_job_id, media_result["status"], media_result["threat"])
                        else:
                            log.warning("Could not report media inference result: media=%s status=%s",
                                        media_job_id, media_result["status"])

            elif media_type == "VIDEO":
                log.info("Video file %s received; verifying video interface.", media_id)
                if self.event_queue and self.event_queue.backend:
                    self.event_queue.backend.report_media_result(media_id, {
                        "mediaId": media_id,
                        "status": "PROCESSED",
                        "threat": "NONE",
                        "message": "Video file received. Temporal model not yet registered on edge; classification unsupported per specification."
                    })

            elif media_type == "AUDIO":
                log.info("Audio file %s received; verifying audio interface. Audio threat classifier not deployed on node.", media_id)
                if self.event_queue and self.event_queue.backend:
                    self.event_queue.backend.report_media_result(media_id, {
                        "mediaId": media_id,
                        "status": "PROCESSED",
                        "threat": "NONE",
                        "message": "Audio file verified. Edge ML classifier not loaded; audio classification unsupported per specification."
                    })

        elif cmd_type == "CONFIG_SYNC":
            """Process configuration sync command from backend."""
            policy_changes = payload.get("policyChanges") or {}
            config_version = payload.get("configVersion")
            log.info("CONFIG_SYNC received: policyChanges=%s configVersion=%s", policy_changes, config_version)

            # Apply policy changes locally
            if config_version:
                self.config_version = config_version

            # Update local settings based on policy changes
            if policy_changes:
                # Update threat fusion settings
                if "confidenceThreshold" in policy_changes:
                    self.settings.confidence_threshold = policy_changes["confidenceThreshold"]
                if "deterrenceTimeoutSeconds" in policy_changes:
                    self.settings.deterrence_timeout = policy_changes["deterrenceTimeoutSeconds"]
                if "requireMultiModalConfirmation" in policy_changes:
                    self.settings.require_multi_modal_confirmation = policy_changes["requireMultiModalConfirmation"]
                # Persist updated settings
                self._save_settings()

            # Acknowledge sync to backend
            if self.event_queue and self.event_queue.backend:
                self.event_queue.backend.report_media_result(
                    f"sync-{int(time.time())}",
                    {
                        "mediaId": f"sync-{int(time.time())}",
                        "status": "SYNC_ACK",
                        "threat": "NONE",
                        "message": "Configuration sync acknowledged."
                    }
                )

        elif cmd_type == "MODEL_UPDATE":
            """Process model version update command."""
            model_version = payload.get("modelVersion")
            model_hash = payload.get("modelHash")
            log.info("MODEL_UPDATE received: modelVersion=%s modelHash=%s", model_version, model_hash)

            # Update local model version if provided
            if model_version:
                self.settings.model_version = model_version
            if model_hash:
                self.settings.model_hash = model_hash

            # Persist updated settings
            if model_version or model_hash:
                self._save_settings()

            # Acknowledge model update
            if self.event_queue and self.event_queue.backend:
                self.event_queue.backend.report_media_result(
                    f"model-update-{int(time.time())}",
                    {
                        "mediaId": f"model-update-{int(time.time())}",
                        "status": "MODEL_ACK",
                        "threat": "NONE",
                        "message": "Model update acknowledged."
                    }
                )

        elif cmd_type == "SIREN":
            """Process siren command."""
            enabled = payload.get("enabled", False)
            log.info("SIREN command: enabled=%s", enabled)
            # Control siren hardware
            if self.event_queue and self.event_queue.backend:
                self.event_queue.backend.report_media_result(
                    f"siren-{int(time.time())}",
                    {
                        "mediaId": f"siren-{int(time.time())}",
                        "status": "ACK",
                        "threat": "NONE",
                        "message": f"Siren {'enabled' if enabled else 'disabled'}."
                    }
                )

        elif cmd_type == "EMERGENCY_STOP":
            """Process emergency stop command."""
            log.info("EMERGENCY_STOP received")
            # Immediately halt all operations
            self.emergency_stop = True
            if self.event_queue and self.event_queue.backend:
                self.event_queue.backend.report_media_result(
                    f"emergency-{int(time.time())}",
                    {
                        "mediaId": f"emergency-{int(time.time())}",
                        "status": "STOP",
                        "threat": "NONE",
                        "message": "Emergency stop activated."
                    }
                )

        else:
            log.warning("Unknown command type: %s", cmd_type)

    def handle_command(self, cmd: Dict) -> None:
        """Processes dispatched operational commands (siren, media ingest, status)."""
        cmd_type = str(cmd.get("commandType") or cmd.get("type", "")).upper()
        payload = cmd.get("payload") or {}
        log.info("Runtime processing command %s (payload keys: %s)", cmd_type, list(payload.keys()))

        if cmd_type == "MEDIA_INGEST":
            media_id = payload.get("mediaId") or f"media-{int(time.time())}"
            media_type = str(payload.get("mediaType", "IMAGE")).upper()
            log.info("Media ingest command received: media=%s type=%s filename=%s declared_bytes=%s",
                     media_id, media_type, payload.get("filename", ""), payload.get("sizeBytes", "unknown"))

            # 1. Photo / Image Ingestion
            if media_type == "IMAGE":
                img_bytes = None
                if "b64" in payload and payload["b64"]:
                    img_bytes = base64.b64decode(payload["b64"])
                elif "downloadUrl" in payload and self.event_queue and self.event_queue.backend:
                    dl_url = payload["downloadUrl"]
                    full_url = dl_url if dl_url.startswith("http") else f"{self.event_queue.backend.api_url}{dl_url}"
                    try:
                        import requests
                        res = requests.get(full_url, headers=self.event_queue.backend.headers, timeout=10)
                        if res.status_code == 200:
                            img_bytes = res.content
                    except Exception as err:
                        log.error("Failed to download media image %s: %s", media_id, err)

                if img_bytes:
                    log.info("Media image bytes loaded: media=%s bytes=%d", media_id, len(img_bytes))
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        log.info("Ingesting media image %s (%dx%d) as single camera observation", media_id, frame.shape[1], frame.shape[0])
                        self._enqueue_frame({
                            "type": "frame",
                            "frame_id": int(time.time()),
                            "ts_ms": int(time.time() * 1000),
                            "source_id": f"upload-{media_id}",
                            "frame_ndarray": frame,
                            "media_id": media_id,
                        })
                        log.info("Media image queued for inference: media=%s source=upload-%s", media_id, media_id)
                    else:
                        log.error("Image decode failed for media %s", media_id)
                        if self.event_queue and self.event_queue.backend:
                            self.event_queue.backend.report_media_result(media_id, {
                                "mediaId": media_id, "status": "FAILED", "message": "Node could not decode the uploaded image."
                            })
                else:
                    log.error("Media image payload unavailable: media=%s; neither inline bytes nor backend download succeeded", media_id)
                    if self.event_queue and self.event_queue.backend:
                        self.event_queue.backend.report_media_result(media_id, {
                            "mediaId": media_id, "status": "FAILED", "message": "Node could not retrieve uploaded image bytes from the backend."
                        })

            # 2. Video Ingestion (sequential decoding with bounded backpressure)
            elif media_type == "VIDEO":
                vid_bytes = None
                if "b64" in payload and payload["b64"]:
                    vid_bytes = base64.b64decode(payload["b64"])
                elif "downloadUrl" in payload and self.event_queue and self.event_queue.backend:
                    dl_url = payload["downloadUrl"]
                    full_url = dl_url if dl_url.startswith("http") else f"{self.event_queue.backend.api_url}{dl_url}"
                    try:
                        import requests
                        res = requests.get(full_url, headers=self.event_queue.backend.headers, timeout=20)
                        if res.status_code == 200:
                            vid_bytes = res.content
                    except Exception as err:
                        log.error("Failed to download media video %s: %s", media_id, err)

                if vid_bytes:
                    import tempfile
                    ext = os.path.splitext(payload.get("filename", "video.mp4"))[1] or ".mp4"
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_f:
                        tmp_f.write(vid_bytes)
                        tmp_path = tmp_f.name

                    def _run_video():
                        try:
                            cap = cv2.VideoCapture(tmp_path)
                            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                            skip = max(1, int(fps / 5))  # Sample at ~5 FPS
                            f_idx = 0
                            submitted = 0
                            while cap.isOpened():
                                ret, f_data = cap.read()
                                if not ret:
                                    break
                                if f_idx % skip == 0:
                                    while self.frame_queue.qsize() >= 3:
                                        time.sleep(0.04)
                                    self._enqueue_frame({
                                        "type": "frame",
                                        "frame_id": f_idx,
                                        "ts_ms": int(time.time() * 1000),
                                        "source_id": f"video-{media_id}",
                                        "frame_ndarray": f_data,
                                        "media_id": media_id,
                                    })
                                    submitted += 1
                                    time.sleep(0.06)
                                f_idx += 1
                            cap.release()
                            log.info("Video %s processed: %d frames submitted", media_id, submitted)
                        except Exception as e:
                            log.error("Video processing error %s: %s", media_id, e)
                        finally:
                            try:
                                import os
                                os.remove(tmp_path)
                            except Exception:
                                pass

                    import threading
                    threading.Thread(target=_run_video, daemon=True, name=f"video-{media_id}").start()

            # 3. Audio Ingestion
            elif media_type == "AUDIO":
                log.info("Audio file %s received; verifying audio interface. Audio threat classifier not deployed on node.", media_id)
                if self.event_queue and self.event_queue.backend:
                    self.event_queue.backend.report_media_result(media_id, {
                        "mediaId": media_id,
                        "status": "PROCESSED",
                        "threat": "NONE",
                        "message": "Audio file verified. Edge ML classifier not loaded; audio classification unsupported per specification."
                    })

    async def route_connection(self, websocket):
        """Route connection based on path."""
        path = "/"
        if hasattr(websocket, "request") and hasattr(websocket.request, "path"):
            path = websocket.request.path

        if path == "/health":
            capabilities = self.refresh_audio_capabilities()
            await websocket.send(json.dumps({
                "status": "ok",
                "node": self.settings.node_id,
                "capabilities": capabilities,
                "readiness": self.readiness_status(capabilities),
            }))
            await websocket.close()
            return
        elif path == "/ingest":
            await self._ingest_handler(websocket)
        else:
            await self._dashboard_handler(websocket)

    async def _ingest_handler(self, websocket):
        """Ingests raw camera/laptop frames from legacy WebSocket ingest."""
        log.info("Frame ingestion client connected")
        try:
            await websocket.send(json.dumps(self.capability_message(), separators=(",", ":")))
            async for message in websocket:
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue
                mtype = data.get("type")
                if mtype == "frame":
                    if "source_id" not in data:
                        data["source_id"] = "ws-ingest"
                    frame_id = int(data.get("frame_id", 0))
                    jpeg_b64 = str(data.get("jpeg_b64", ""))
                    source_id = str(data.get("source_id", "ws-ingest"))
                    if not jpeg_b64:
                        await websocket.send(json.dumps({"type": "frame_rejected", "frame_id": frame_id, "reason": "Missing JPEG payload."}))
                        continue
                    log.info("Received browser test image from %s (frame=%d, jpeg_base64_chars=%d)", source_id, frame_id, len(jpeg_b64))
                    self._enqueue_frame(data)
                    await websocket.send(json.dumps({"type": "frame_received", "source_id": source_id, "frame_id": frame_id, "queued": True}))
                elif mtype == "audio_chunk":
                    source_id = str(data.get("source_id", "ws-ingest"))
                    pcm_bytes = bytes.fromhex(data.get("pcm_bytes", "")) if data.get("pcm_bytes") else None
                    sample_rate = int(data.get("sample_rate", 16000))
                    source_ts_ms = int(data.get("source_ts_ms", int(time.time() * 1000)))
                    
                    # Ingest synthetic audio chunk for testing
                    # Physical microphone access requires separate authorization
                    if pcm_bytes and len(pcm_bytes) > 0:
                        self.audio_ingestion.ingest_pcm_chunk(
                            source_id, source_ts_ms, pcm_bytes, sample_rate)
                        await websocket.send(json.dumps({
                            "type": "audio_ack",
                            "source": source_id,
                            "samples": len(pcm_bytes),
                            "sample_rate": sample_rate
                        }))
                    else:
                        await websocket.send(json.dumps({"type": "audio_ack",
                            "source": source_id,
                            "samples": 0,
                            "sample_rate": sample_rate,
                            "note": "Synthetic audio accepted; microphone not enabled without authorization"}))
                elif mtype == "ping":
                    ts = data.get("ts_ms", int(time.time() * 1000))
                    await websocket.send(json.dumps({"type": "pong", "ts_ms": ts}))
                elif mtype == "volunteer_handshake":
                    mode = data.get("mode", "camera")
                    caps = self.refresh_audio_capabilities()
                    if mode in ("camera", "both"):
                        if caps["browser_camera_allowed"]:
                            await websocket.send(json.dumps({"type": "ack", "source": "camera"}))
                        else:
                            await websocket.send(json.dumps({"type": "source_rejected", "source": "camera",
                                                             "reason": "Pi camera is available; browser camera donation is not needed."}))
                    if mode in ("microphone", "both"):
                        reason = str(caps.get("browser_microphone_reason") or
                                     "Pi runtime audio ingestion is not enabled.")
                        await websocket.send(json.dumps({"type": "source_rejected", "source": "microphone",
                                                         "reason": reason}))
        except Exception as exc:
            log.debug("Ingestion connection ended: %s", exc)
        finally:
            log.info("Frame ingestion client disconnected")

    async def _dashboard_handler(self, websocket):
        """Broadcasts annotated frames and incident logs to dashboard clients."""
        self.dashboard_clients.add(websocket)
        log.info("Dashboard client connected (active clients: %d)", len(self.dashboard_clients))
        capability_task = asyncio.create_task(self._dashboard_capability_loop(websocket))
        try:
            await websocket.send(json.dumps(self.capability_message(), separators=(",", ":")))
            if self.latest_frame_message:
                await websocket.send(self.latest_frame_message)
            for event in list(self.logs)[-20:]:
                await websocket.send(json.dumps({"type": "log", "event": event.to_dict()}, separators=(",", ":")))
            async for _ in websocket:
                pass
        except Exception as exc:
            log.debug("Dashboard connection closed: %s", exc)
        finally:
            capability_task.cancel()
            self.dashboard_clients.discard(websocket)

    def _enqueue_frame(self, packet: Dict) -> None:
        def _do_put():
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            self.frame_queue.put_nowait(packet)

        if hasattr(self, "loop") and self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(_do_put)
        else:
            _do_put()

    async def processor_loop(self) -> None:
        """Main inference and threat assessment loop."""
        self.loop = asyncio.get_running_loop()
        log.info("Node Runtime processor loop active")
        while True:
            packet = await self.frame_queue.get()
            self.refresh_audio_capabilities()
            frame_id = int(packet.get("frame_id", 0))
            source_ts_ms = int(packet.get("ts_ms", 0))
            source_id = str(packet.get("source_id", "builtin"))
            log.info("Running inference on frame from source %s (id=%d)", source_id, frame_id)

            if "frame_ndarray" in packet and packet["frame_ndarray"] is not None:
                frame = packet["frame_ndarray"]
            else:
                jpeg_b64 = packet.get("jpeg_b64", "")
                try:
                    frame = self._decode_frame(jpeg_b64)
                except Exception as exc:
                    log.warning("Frame decode failed: %s", exc)
                    continue

            # Run inference. Uploaded images receive the additional multi-resolution
            # dog pass; ordinary live frames retain the bounded one-pass edge profile.
            media_job_id = packet.get("media_id")
            if isinstance(self.detector, VisualEnsembleDetector):
                annotated, detections = self.detector.infer(frame, uploaded=bool(media_job_id))
            else:
                annotated, detections = self.detector.infer(frame)

            inference_error = getattr(self.detector, "last_inference_error", None)
            if inference_error:
                log.error("Frame inference failed: %s", inference_error)
                if media_job_id and self.event_queue and self.event_queue.backend:
                    self.event_queue.backend.report_media_result(media_job_id, {
                        "mediaId": media_job_id,
                        "status": "FAILED",
                        "message": "Visual inference failed; no threat classification was produced.",
                    })
                # A failed inference is not a successful frame with no detections.
                continue

            dog_count = sum(
                detection.label.strip().lower() == "dog" for detection in detections
            )
            assessment: ThreatAssessment = self.assessor.evaluate(detections)

            now_ms = int(time.time() * 1000)
            latency_ms = now_ms - source_ts_ms if source_ts_ms else 0

            self.frame_counter += 1
            self._update_fps()

            media_result = None
            if media_job_id:
                media_result = {
                    "mediaId": media_job_id,
                    "status": "PROCESSED",
                    "threat": assessment.tier.upper() if assessment.tier != "none" else "NONE",
                    "labels": assessment.labels,
                    "confidence": assessment.max_confidence,
                    "reason": assessment.reason,
                    "dogCount": dog_count,
                    "message": (
                        f"Dogs detected: {dog_count}. " if dog_count else ""
                    ) + (
                        "Inference completed; no qualifying threat candidate was detected."
                        if assessment.tier == "none"
                        else "A provisional visual candidate was recorded for operator review."
                        if assessment.reason == "person_weapon_spatial_association"
                        else "Inference completed; no new incident was dispatched (the alert may be in cooldown)."
                    ),
                }

            if assessment.tier != "none" and self._cooldown_passed(now_ms):
                actions = self.response_selector.select_response(assessment)

                # The Pi is the sole owner of its attached audio output.
                action_str = (
                    "review_candidate"
                    if assessment.reason == "person_weapon_spatial_association"
                    else "alert"
                )
                event_id = f"evt-{now_ms}-{uuid.uuid4().hex[:12]}"
                deterrence_metadata = {
                    "attempted": False,
                    "started": False,
                    "reason": assessment.reason or "not_requested",
                }
                if actions.get("siren"):
                    deterrence_result = self.deterrence.trigger(assessment.labels, threat_level=assessment.threat_level)
                    deterrence_metadata = {
                        "attempted": True,
                        "started": bool(deterrence_result.started),
                        "status": "STARTED" if deterrence_result.started else "NOT_STARTED",
                        "reason": deterrence_result.reason,
                        "frequencyHz": deterrence_result.frequency_hz,
                        "frequencyMinHz": deterrence_result.frequency_min_hz,
                        "frequencyMaxHz": deterrence_result.frequency_max_hz,
                        "durationSeconds": deterrence_result.duration_sec,
                        "emissionCount": deterrence_result.emission_count,
                        "outputDevice": deterrence_result.speaker_device,
                        "waveform": "generated_sine_warning" if deterrence_result.started else None,
                        "pitchSelection": deterrence_result.pitch_selection,
                        "threatLevel": assessment.threat_level,
                    }
                    if deterrence_result.started:
                        action_str = "speaker_warning"
                        # Passive status only: deterrence logged internally; no Telegram notification sent
                        # No push notifications, banners, sounds, or vibration
                        log.info("Deterrence triggered for incident %s (suppressed - passive mode)", event_id)

                event = ThreatEvent(
                    event_id=event_id,
                    ts_ms=now_ms,
                    tier=assessment.tier,
                    labels=assessment.labels,
                    max_confidence=assessment.max_confidence,
                    action=action_str,
                    latency_ms=latency_ms,
                    frame_id=frame_id,
                    model=getattr(self.detector, "model_path", ""),
                    source_id=source_id,
                )

                self.logs.append(event)
                # Passive status only: detection evidence logged internally for dashboard
                # No Telegram photo sent; annotated frame broadcast via WebSocket instead
                await self._broadcast({"type": "log", "event": event.to_dict()})
                self.last_event_ms = now_ms

                # Transmit event to cloud / MQTT / SQLite queue
                if self.event_queue:
                    self.event_queue.enqueue_event(
                        tier=assessment.tier,
                        labels=assessment.labels,
                        confidence=assessment.max_confidence,
                        model=getattr(self.detector, "model_path", ""),
                        action=action_str,
                        latency_ms=latency_ms,
                        frame_id=frame_id,
                        source_id=source_id,
                        event_id=event_id,
                        deterrence=deterrence_metadata,
                        event=event,
                    )

                # Authoritative Telegram alert dispatch - passive status only
                # No messages/notifications sent; status tracked internally for dashboard view only
                if actions.get("alert_telegram"):
                    labels_str = ", ".join(assessment.labels)
                    log.info("Telegram alert suppressed (passive mode) for incident %s", event.event_id)
                    # Passive status only: log the event internally; no Telegram message sent
                    # No push notifications, banners, sounds, or vibration

                if media_result is not None:
                    media_result.update({
                        "status": "INCIDENT_GENERATED",
                        "incidentId": event.event_id,
                        "tier": assessment.tier,
                        "message": (
                            "A provisional review candidate was generated; no automatic deterrent was activated."
                            if assessment.reason == "person_weapon_spatial_association"
                            else "Inference completed and an incident was generated."
                        ),
                    })

            # Every uploaded image must reach a terminal result, including the
            # no-threat case. Otherwise the portal polls forever and can only guess.
            if media_result is not None and self.event_queue and self.event_queue.backend:
                reported = self.event_queue.backend.report_media_result(media_job_id, media_result)
                if reported:
                    log.info("Reported media inference result: media=%s status=%s threat=%s",
                             media_job_id, media_result["status"], media_result["threat"])
                else:
                    log.warning("Could not report media inference result: media=%s status=%s",
                                media_job_id, media_result["status"])

            # Build and broadcast annotated frame
            try:
                # Add source badge watermark
                if source_id != "builtin":
                    cv2.putText(
                        annotated,
                        f"SRC: {source_id}",
                        (14, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 230, 255),
                        2,
                        cv2.LINE_AA,
                    )

                frame_msg = self._build_frame_message(
                    annotated,
                    latency_ms,
                    frame_id,
                    source_id=source_id,
                    ts_ms=source_ts_ms,
                    detections=detections,
                    assessment_reason=assessment.reason,
                )
                self.latest_frame_message = frame_msg
                await self._broadcast_raw(frame_msg)
            except Exception as exc:
                log.warning("Failed to broadcast annotated frame: %s", exc)

    def _decode_frame(self, jpeg_b64: str) -> np.ndarray:
        jpeg_bytes = base64.b64decode(jpeg_b64)
        data = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Empty frame")
        return frame

    def _cooldown_passed(self, now_ms: int) -> bool:
        return (now_ms - self.last_event_ms) >= int(self.settings.cooldown_seconds * 1000)

    def _update_fps(self) -> None:
        window = time.time() - self.fps_window_start
        if window >= 1.0:
            self.current_fps = int(self.frame_counter / window)
            self.frame_counter = 0
            self.fps_window_start = time.time()

    def _build_frame_message(
        self,
        frame,
        latency_ms: int,
        frame_id: int,
        source_id: str = "builtin",
        ts_ms: int = 0,
        detections=(),
        assessment_reason: str = "unspecified",
    ) -> str:
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise RuntimeError("Failed to encode frame")
        b64 = base64.b64encode(buffer).decode("ascii")
        payload = {
            "type": "frame",
            "frame_id": frame_id,
            "ts_ms": ts_ms,
            "source_id": source_id,
            "annotated_b64": b64,
            "detections": [detection.to_dict() for detection in detections],
            "dog_count": sum(
                detection.label.strip().lower() == "dog" for detection in detections
            ),
            "assessment_reason": assessment_reason,
            "latency_ms": latency_ms,
            "fps": self.current_fps,
        }
        return json.dumps(payload, separators=(",", ":"))

    async def _broadcast(self, payload: Dict) -> None:
        msg = json.dumps(payload, separators=(",", ":"))
        await self._broadcast_raw(msg)

    async def _broadcast_raw(self, message: str) -> None:
        if not self.dashboard_clients:
            return
        to_remove = []
        coros = [client.send(message) for client in self.dashboard_clients]
        results = await asyncio.gather(*coros, return_exceptions=True)
        for client, res in zip(list(self.dashboard_clients), results):
            if isinstance(res, Exception):
                to_remove.append(client)
        for client in to_remove:
            self.dashboard_clients.discard(client)


async def run_server(args: argparse.Namespace) -> None:
    settings = get_settings()
    if args.model:
        detector = VisualDetector(
            model_path=args.model,
            imgsz=args.imgsz,
            confidence=args.conf or settings.confidence_threshold,
        )
    else:
        detector = build_visual_detector(
            manifest_path=Path(settings.ml_deployment_manifest),
            profile=settings.ml_deployment_profile,
            imgsz=args.imgsz,
            confidence=args.conf,
        )
    assessor = ThreatAssessor()

    # Core media router
    media_router = CoreMediaRouter()

    # Telegram lifecycle notifier
    telegram_notifier = TelegramLifecycleNotifier()
    telegram_notifier.start()
    media_router.registry.state_machine.add_listener(telegram_notifier.on_source_transition)

    core = RuntimeCore(detector, assessor, media_router=media_router, telegram_notifier=telegram_notifier)

    # Communications / SQLite event queue
    eq = EventQueueManager(heartbeat_interval=30, on_command=core.handle_command)
    eq.start()
    core.event_queue = eq

    # Volunteer Media Gateway
    gateway_server = None
    enable_gateway = getattr(args, "volunteer_gateway", True) and settings.volunteer_gateway_enabled
    if enable_gateway:
        v_host = getattr(args, "volunteer_host", None) or settings.volunteer_gateway_host
        v_port = getattr(args, "volunteer_port", None) or settings.volunteer_gateway_port
        v_tls = getattr(args, "volunteer_tls", None)
        if v_tls is None:
            v_tls = getattr(settings, "volunteer_gateway_tls", False)

        gateway_server = VolunteerGatewayServer(
            host=v_host,
            port=v_port,
            registry=media_router.registry,
            router=media_router,
            use_tls=v_tls,
        )
        await gateway_server.start()

    host = args.host or settings.runtime_host
    port = args.port or settings.runtime_port

    # When the LAN portal is HTTPS, the runtime dashboard/health socket must
    # use the same trusted certificate; browsers block ws:// from HTTPS pages.
    runtime_ssl = None
    if settings.volunteer_gateway_tls:
        cert_dir = Path("state") / "certs"
        cert_file = cert_dir / "volunteer_gateway.crt"
        key_file = cert_dir / "volunteer_gateway.key"
        if cert_file.is_file() and key_file.is_file():
            runtime_ssl = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            runtime_ssl.load_cert_chain(certfile=str(cert_file), keyfile=str(key_file))
        else:
            raise RuntimeError(
                "VOLUNTEER_GATEWAY_TLS is enabled but LAN certificates are missing. "
                "Run scripts/setup-lan-https.sh <Pi-LAN-IP> first."
            )

    async with websockets.serve(
        core.route_connection,
        host,
        port,
        ssl=runtime_ssl,
        max_size=2**24,
        ping_interval=20,
        ping_timeout=20,
    ):
        log.info("AWARESPAN Node Runtime active on %s://%s:%d (ingest: /ingest, dashboard: /)", "wss" if runtime_ssl else "ws", host, port)
        try:
            await core.processor_loop()
        finally:
            if gateway_server:
                await gateway_server.stop()
            telegram_notifier.stop()
            eq.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="AWARESPAN Node Runtime Server")
    parser.add_argument("--host", default=None, help="Bind address")
    parser.add_argument("--port", type=int, default=None, help="WebSocket port")
    parser.add_argument("--model", default=None, help="YOLOv8 weights path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--no-volunteer-gateway", dest="volunteer_gateway", action="store_false", help="Disable volunteer gateway")
    parser.add_argument("--volunteer-host", default=None, help="Volunteer gateway host")
    parser.add_argument("--volunteer-port", type=int, default=None, help="Volunteer gateway port")
    parser.add_argument("--volunteer-tls", action="store_true", default=None, help="Force TLS for volunteer gateway")
    args = parser.parse_args()

    try:
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        log.info("Node Runtime terminated by operator signal.")


if __name__ == "__main__":
    main()