"""Pi speaker output tests with ALSA device enumeration and playback mocked."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import wave

from node_runtime.deterrence import siren as siren_module


class RunningProcess:
    def poll(self):
        return None

    def wait(self):
        return 0


def _settings(tmp_path):
    return SimpleNamespace(
        siren_file=str(tmp_path / "speaker" / "warning.wav"),
        speaker_enabled=True,
        speaker_commissioned=True,
        siren_enabled=True,
        deterrence_cooldown_sec=30.0,
        speaker_device="default",
        deterrence_frequency_min_hz=900.0,
        deterrence_frequency_max_hz=1100.0,
        deterrence_duration_sec=0.08,
        deterrence_output_amplitude=0.08,
        deterrence_state_file=str(tmp_path / "state" / "deterrence.json"),
    )


def _mock_hardware(monkeypatch):
    monkeypatch.setattr(siren_module.shutil, "which", lambda _: "/usr/bin/aplay")
    monkeypatch.setattr(
        siren_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="card 0: USB [USB Audio], device 0: USB Audio [USB Audio]\n", stderr=""
        ),
    )
    monkeypatch.setattr(siren_module.subprocess, "Popen", lambda *args, **kwargs: RunningProcess())


def test_warning_uses_new_random_pitch_within_bounded_band(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    _mock_hardware(monkeypatch)
    # Deterministically drive distinct values through the secure random API.
    values = iter([12, 187])
    monkeypatch.setattr(siren_module.secrets, "randbelow", lambda _span: next(values))

    controller = siren_module.DeterrenceController(enabled=True)
    first = controller.trigger(["person"])
    assert first.started is True
    assert first.frequency_hz == 912.0
    assert 900 <= first.frequency_hz <= 1100
    assert first.duration_sec == 0.08

    # Simulate the next eligible warning after the mandatory cooldown.
    controller.last_trigger_time -= 31
    second = controller.trigger(["dog"])
    assert second.started is True
    assert second.frequency_hz == 1087.0
    assert second.frequency_hz != first.frequency_hz
    assert second.emission_count == 2

    with wave.open(settings.siren_file, "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 22050
        assert audio.getnframes() > 0
    state = json.loads(Path(settings.deterrence_state_file).read_text())
    assert state["emission_count"] == 2
    assert state["last_trigger_time_epoch"] > 0
    # A process restart must retain the cooldown rather than resetting it.
    restarted = siren_module.DeterrenceController(enabled=True)
    blocked = restarted.trigger(["person"])
    assert blocked.started is False
    assert blocked.reason.startswith("cooldown_")


def test_output_probe_fails_closed_without_playback_card(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    monkeypatch.setattr(siren_module.shutil, "which", lambda _: "/usr/bin/aplay")
    monkeypatch.setattr(siren_module.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="No soundcards found.\n", stderr=""))
    popen = Mock()
    monkeypatch.setattr(siren_module.subprocess, "Popen", popen)

    controller = siren_module.DeterrenceController(enabled=True)
    result = controller.trigger(["person"])
    assert result.started is False
    assert result.reason == "no_alsa_playback_card"
    popen.assert_not_called()


def test_speaker_disabled_never_claims_playback(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    popen = Mock()
    monkeypatch.setattr(siren_module.subprocess, "Popen", popen)
    controller = siren_module.DeterrenceController(enabled=False)
    result = controller.trigger(["dog"])
    assert result.started is False
    assert result.reason == "speaker_disabled"
    popen.assert_not_called()


def test_default_output_policy_fails_closed_until_commissioned(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.speaker_enabled = False
    settings.siren_enabled = False
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    popen = Mock()
    monkeypatch.setattr(siren_module.subprocess, "Popen", popen)

    controller = siren_module.DeterrenceController()
    result = controller.trigger(["person"])
    assert result.started is False
    assert result.reason == "speaker_disabled"
    popen.assert_not_called()


def test_telegram_reports_only_real_playback_and_exact_pitch(tmp_path, monkeypatch):
    from node_runtime.monitoring import telegram_lifecycle as telegram_module

    settings = _settings(tmp_path)
    settings.node_id = "test-node"
    settings.telegram_queue_path = str(tmp_path / "telegram.db")
    sent = []
    monkeypatch.setattr(telegram_module, "get_settings", lambda: settings)
    monkeypatch.setattr(telegram_module, "send_message", lambda text, chat_id=None: sent.append(text) or True)
    notifier = telegram_module.TelegramLifecycleNotifier(db_path=str(tmp_path / "telegram.db"))

    notifier.notify_deterrence(["person"], SimpleNamespace(started=False), "evt-no-playback")
    assert sent == []

    result = SimpleNamespace(
        started=True, emission_count=4, frequency_hz=987.0,
        frequency_min_hz=900.0, frequency_max_hz=1100.0, duration_sec=1.5,
    )
    notifier.notify_deterrence(["dog"], result, "evt-4")
    assert len(sent) == 1
    for expected in ("dog", "Emission: #4", "987 Hz (randomly selected)", "Duration: 1.50s", "Playback: Started", "evt-4"):
        assert expected in sent[0]


def test_threat_level_selects_deterministic_frequency(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    _mock_hardware(monkeypatch)

    controller = siren_module.DeterrenceController(enabled=True)
    result = controller.trigger(["knife"], threat_level="CRITICAL")

    assert result.started is True
    assert result.frequency_hz == 1100.0
    assert result.frequency_min_hz == 900.0
    assert result.frequency_max_hz == 1100.0
    assert result.threat_level == "CRITICAL"
    assert result.pitch_selection == "severity_cue"


def test_unknown_threat_level_keeps_randomized_fallback(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    _mock_hardware(monkeypatch)
    monkeypatch.setattr(siren_module.secrets, "randbelow", lambda _span: 25)

    controller = siren_module.DeterrenceController(enabled=True)
    result = controller.trigger(["person"], threat_level="UNCLASSIFIED")

    assert result.started is True
    assert result.frequency_hz == 925.0
    assert result.pitch_selection == "random_warning"

def test_uncommissioned_output_is_blocked(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    settings.speaker_commissioned = False
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    popen = Mock()
    monkeypatch.setattr(siren_module.subprocess, "Popen", popen)
    result = siren_module.DeterrenceController(enabled=True).trigger(["person"])
    assert not result.started
    assert result.reason == "speaker_not_commissioned"
    popen.assert_not_called()


def test_concurrent_warning_cannot_bypass_cooldown(tmp_path, monkeypatch):
    import threading
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    _mock_hardware(monkeypatch)
    controller = siren_module.DeterrenceController(enabled=True)
    entered, unblock = threading.Event(), threading.Event()
    original = controller._generate_warning_asset
    def generate(pitch):
        entered.set()
        assert unblock.wait(3)
        return original(pitch)
    monkeypatch.setattr(controller, "_generate_warning_asset", generate)
    results = []
    active = threading.Thread(target=lambda: results.append(controller.trigger(["person"])))
    active.start()
    try:
        assert entered.wait(3)
        assert controller.trigger(["person"]).reason == "speaker_busy"
    finally:
        unblock.set()
        active.join(3)
    assert not active.is_alive()
    assert results[0].started
    assert controller.emission_count == 1
    assert controller.trigger(["person"]).reason.startswith("cooldown_")


def test_generated_waveform_has_bounded_amplitude_and_no_prerecorded_dependency(tmp_path, monkeypatch):
    import struct
    settings = _settings(tmp_path)
    monkeypatch.setattr(siren_module, "get_settings", lambda: settings)
    controller = siren_module.DeterrenceController(enabled=True)
    assert not Path(settings.siren_file).exists()
    assert controller._generate_warning_asset()
    with wave.open(settings.siren_file, "rb") as audio:
        assert audio.getnframes() == int(audio.getframerate() * settings.deterrence_duration_sec)
        pcm = list(struct.iter_unpack("<h", audio.readframes(audio.getnframes())))
        assert 0 < max(abs(v[0]) for v in pcm) <= 32767 * settings.deterrence_output_amplitude
        assert pcm[0][0] == 0
    assert not list(Path(settings.siren_file).parent.glob(".warning-*.wav"))

def test_notification_distinguishes_selection_from_unknown_severity(tmp_path, monkeypatch):
    from node_runtime.monitoring import telegram_lifecycle as telegram_module
    settings = _settings(tmp_path)
    settings.node_id = "test-node"
    settings.telegram_queue_path = str(tmp_path / "telegram.db")
    monkeypatch.setattr(telegram_module, "get_settings", lambda: settings)
    sent = []
    monkeypatch.setattr(telegram_module, "send_message", lambda text, chat_id=None: sent.append(text) or True)
    notifier = telegram_module.TelegramLifecycleNotifier(db_path=str(tmp_path / "telegram.db"))
    common = dict(started=True, emission_count=1, frequency_hz=950.0, duration_sec=.08)
    notifier.notify_deterrence(["person"], SimpleNamespace(**common, threat_level="UNCLASSIFIED", pitch_selection="random_warning"), "one")
    notifier.notify_deterrence(["person"], SimpleNamespace(**common, threat_level="MEDIUM", pitch_selection="severity_cue"), "two")
    assert "randomly selected" in sent[0]
    assert "severity cue: MEDIUM" in sent[1]
