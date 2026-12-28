"""Local camera and microphone discovery for capability negotiation."""
from __future__ import annotations

import fcntl
import glob
import os
import struct
import subprocess
from typing import Dict, List


_VIDIOC_QUERYCAP = (2 << 30) | (104 << 16) | (ord("V") << 8)
_V4L2_CAP_DEVICE_CAPS = 0x80000000
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_VIDEO_CAPTURE_MPLANE = 0x00001000
_V4L2_CAP_VIDEO_M2M = 0x00004000
_V4L2_CAP_VIDEO_M2M_MPLANE = 0x00008000


def _query_v4l2_capabilities(path: str) -> Dict[str, object] | None:
    """Read V4L2 driver, bus and effective device capabilities without streaming."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        raw = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, raw, True)
        nul = bytes([0])
        driver = bytes(raw[0:16]).split(nul, 1)[0].decode("utf-8", "replace")
        bus_info = bytes(raw[48:80]).split(nul, 1)[0].decode("utf-8", "replace")
        capabilities = struct.unpack_from("=I", raw, 84)[0]
        device_caps = struct.unpack_from("=I", raw, 88)[0]
        effective = device_caps if capabilities & _V4L2_CAP_DEVICE_CAPS else capabilities
        return {"driver": driver, "bus_info": bus_info, "capabilities": effective}
    except OSError:
        return None
    finally:
        os.close(fd)


def _video_devices() -> List[str]:
    """Return external V4L2 capture devices, excluding Pi ISP and decoder nodes.

    Raspberry Pi 5 exposes many /dev/video nodes for its ISP and HEVC decoder
    even with no camera connected. Require real capture capability, reject
    memory-to-memory nodes, and require a non-platform hardware bus (USB/PCI).
    """
    devices: List[str] = []
    for path in sorted(glob.glob("/dev/video*")):
        if not os.path.exists(path) or not os.access(path, os.R_OK | os.W_OK):
            continue
        info = _query_v4l2_capabilities(path)
        if not info:
            continue
        caps = int(info["capabilities"])
        capture = caps & (_V4L2_CAP_VIDEO_CAPTURE | _V4L2_CAP_VIDEO_CAPTURE_MPLANE)
        m2m = caps & (_V4L2_CAP_VIDEO_M2M | _V4L2_CAP_VIDEO_M2M_MPLANE)
        bus = str(info["bus_info"]).strip().lower()
        if not capture or m2m or not bus or bus.startswith("platform:"):
            continue
        devices.append(path)
    return devices


def _capture_devices() -> List[str]:
    """Return ALSA capture PCM devices without confusing playback-only cards."""
    devices: List[str] = []
    try:
        with open('/proc/asound/pcm', encoding='utf-8') as pcm:
            for line in pcm:
                if 'capture' in line.lower():
                    devices.append(line.strip())
    except OSError:
        pass
    if not devices:
        try:
            result = subprocess.run(
                ['arecord', '-l'], capture_output=True, text=True,
                timeout=2, check=False,
            )
            if result.returncode == 0:
                devices = [line.strip() for line in result.stdout.splitlines()
                           if line.strip().startswith('card ')]
        except (OSError, subprocess.SubprocessError):
            pass
    return devices


def detect_media_capabilities() -> Dict[str, object]:
    """Detect physical capture devices; never infer microphone from speaker output."""
    cameras = _video_devices()
    microphones = _capture_devices()
    return {
        'camera_available': bool(cameras),
        'camera_devices': cameras,
        'microphone_available': bool(microphones),
        'microphone_devices': microphones,
    }
