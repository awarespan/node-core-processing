from types import SimpleNamespace

from node_runtime.main import RuntimeCore


def test_readiness_separates_local_inference_from_backend_and_audio_readiness():
    core = RuntimeCore.__new__(RuntimeCore)
    core.detector = object()
    core.assessor = object()
    core.event_queue = object()
    core.settings = SimpleNamespace(node_id="node-test", device_secret="device-secret")
    core.deterrence = SimpleNamespace(enabled=False)
    capabilities = {
        "camera_available": False,
        "browser_camera_allowed": True,
        "browser_microphone_allowed": False,
    }

    readiness = core.readiness_status(capabilities)

    assert readiness == {
        "local_inference_ready": True,
        "live_video_source_ready": True,
        "offline_incident_queue_ready": True,
        "backend_identity_available": True,
        "audio_ingestion_ready": False,
        "audio_inference_ready": False,
        "deterrence_enabled": False,
    }
