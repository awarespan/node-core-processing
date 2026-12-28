from node_runtime.media import device_capabilities as caps


def test_reports_physical_capture_devices(monkeypatch):
    monkeypatch.setattr(caps, '_video_devices', lambda: ['/dev/video0'])
    monkeypatch.setattr(caps, '_capture_devices', lambda: ['card 1: USB [USB], device 0: USB Audio [USB Audio]'])
    result = caps.detect_media_capabilities()
    assert result['camera_available'] is True
    assert result['microphone_available'] is True
    assert result['camera_devices'] == ['/dev/video0']


def test_reports_missing_devices_without_guessing(monkeypatch):
    monkeypatch.setattr(caps, '_video_devices', lambda: [])
    monkeypatch.setattr(caps, '_capture_devices', lambda: [])
    result = caps.detect_media_capabilities()
    assert result['camera_available'] is False
    assert result['microphone_available'] is False
    assert result['camera_devices'] == []
    assert result['microphone_devices'] == []



def test_video_devices_exclude_internal_isp_and_memory_to_memory_nodes(monkeypatch):
    monkeypatch.setattr(caps.glob, "glob", lambda _pattern: [
        "/dev/video19", "/dev/video24", "/dev/video0", "/dev/video1",
    ])
    monkeypatch.setattr(caps.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(caps.os, "access", lambda _path, _mode: True)
    infos = {
        "/dev/video19": {
            "driver": "rpi-hevc-dec", "bus_info": "platform:rpi-hevc-dec",
            "capabilities": caps._V4L2_CAP_VIDEO_M2M_MPLANE,
        },
        "/dev/video24": {
            "driver": "pispbe", "bus_info": "platform:1000880000.pisp_be",
            "capabilities": caps._V4L2_CAP_VIDEO_CAPTURE_MPLANE,
        },
        "/dev/video0": {
            "driver": "uvcvideo", "bus_info": "usb-0000:01:00.0-1",
            "capabilities": caps._V4L2_CAP_VIDEO_CAPTURE,
        },
        "/dev/video1": None,
    }
    monkeypatch.setattr(caps, "_query_v4l2_capabilities", lambda path: infos[path])

    assert caps._video_devices() == ["/dev/video0"]


def test_video_devices_fail_closed_when_v4l2_query_is_unavailable(monkeypatch):
    monkeypatch.setattr(caps.glob, "glob", lambda _pattern: ["/dev/video0"])
    monkeypatch.setattr(caps.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(caps.os, "access", lambda _path, _mode: True)
    monkeypatch.setattr(caps, "_query_v4l2_capabilities", lambda _path: None)

    assert caps._video_devices() == []


def test_browser_camera_permission_follows_volunteer_gateway_not_local_camera(monkeypatch):
    from types import SimpleNamespace
    from node_runtime import main as node_main

    core = node_main.RuntimeCore.__new__(node_main.RuntimeCore)
    core.settings = SimpleNamespace(
        siren_enabled=False, speaker_enabled=False, volunteer_gateway_enabled=True,
    )
    core.deterrence = SimpleNamespace(
        hardware_status=lambda refresh=False: {"available": False},
        commissioned=False, enabled=False,
    )
    core.response_selector = SimpleNamespace(siren_enabled=False)
    monkeypatch.setattr(node_main, "detect_media_capabilities", lambda: {
        "camera_available": True, "camera_devices": ["/dev/video0"],
        "microphone_available": False, "microphone_devices": [],
    })

    result = core.refresh_audio_capabilities()

    assert result["browser_camera_allowed"] is True
    assert result["camera_available"] is True
    assert result["browser_microphone_allowed"] is False


def test_browser_camera_permission_is_off_when_volunteer_gateway_is_disabled(monkeypatch):
    from types import SimpleNamespace
    from node_runtime import main as node_main

    core = node_main.RuntimeCore.__new__(node_main.RuntimeCore)
    core.settings = SimpleNamespace(
        siren_enabled=False, speaker_enabled=False, volunteer_gateway_enabled=False,
    )
    core.deterrence = SimpleNamespace(
        hardware_status=lambda refresh=False: {"available": False},
        commissioned=False, enabled=False,
    )
    core.response_selector = SimpleNamespace(siren_enabled=False)
    monkeypatch.setattr(node_main, "detect_media_capabilities", lambda: {
        "camera_available": False, "camera_devices": [],
        "microphone_available": False, "microphone_devices": [],
    })

    result = core.refresh_audio_capabilities()

    assert result["browser_camera_allowed"] is False
