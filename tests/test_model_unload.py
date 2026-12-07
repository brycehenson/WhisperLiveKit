import asyncio
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")


class DummyASR:
    def __init__(self):
        self.loaded = True
        self.unload_calls = 0
        self.ensure_calls = 0
        self.keep_cpu_cache_values = []

    def ensure_model_loaded(self):
        self.ensure_calls += 1
        self.loaded = True

    def unload_model(self, keep_cpu_cache=True):
        self.unload_calls += 1
        self.keep_cpu_cache_values.append(keep_cpu_cache)
        was_loaded = self.loaded
        self.loaded = False
        return {"loaded_before": was_loaded, "cpu_cached": keep_cpu_cache}

    def model_status(self):
        return {
            "loaded": self.loaded,
            "unloaded": not self.loaded,
            "cpu_cached": False,
        }


def make_engine(asr=None):
    from whisperlivekit.core import TranscriptionEngine

    TranscriptionEngine.reset()
    engine = TranscriptionEngine.__new__(TranscriptionEngine)
    engine.asr = asr
    engine.config = SimpleNamespace(
        backend="dummy",
        model_auto_unload_timeout_seconds=30.0,
        model_unload_strategy="move_to_cpu",
    )
    engine._lifecycle_lock = threading.RLock()
    engine._active_sessions = 0
    engine._auto_unload_timer = None
    engine._auto_unload_generation = 0
    return engine


def test_unload_delegates_to_backend_when_idle():
    """An idle engine delegates unload and reports the effective strategy."""
    asr = DummyASR()
    engine = make_engine(asr)

    result = engine.unload_model()

    assert result["unloaded"] is True
    assert result["loaded_before"] is True
    assert result["strategy"] == "move_to_cpu"
    assert result["cpu_cached"] is True
    assert asr.unload_calls == 1
    assert asr.keep_cpu_cache_values == [True]
    assert engine.model_status()["loaded"] is False


def test_drop_strategy_delegates_without_cpu_cache():
    """Drop releases the backend without a CPU cache."""
    asr = DummyASR()
    engine = make_engine(asr)
    engine.config.model_unload_strategy = "drop"

    result = engine.unload_model()

    assert result["strategy"] == "drop"
    assert result["cpu_cached"] is False
    assert asr.keep_cpu_cache_values == [False]


def test_unload_refuses_while_session_active():
    """An active session prevents model unload."""
    asr = DummyASR()
    engine = make_engine(asr)
    engine.register_session()

    result = engine.unload_model()

    assert result == {
        "unloaded": False,
        "reason": "active_sessions",
        "active_sessions": 1,
    }
    assert asr.unload_calls == 0
    assert engine.model_status()["loaded"] is True


def test_ensure_model_loaded_delegates_to_backend():
    """A previously unloaded model is loaded before use."""
    asr = DummyASR()
    asr.loaded = False
    engine = make_engine(asr)

    result = engine.ensure_model_loaded()

    assert result["loaded"] is True
    assert asr.ensure_calls == 1


def test_positive_timeout_schedules_auto_unload():
    """An enabled timeout schedules unload after the last session."""
    engine = make_engine(DummyASR())

    engine.register_session()
    engine.unregister_session()

    assert engine._auto_unload_timer is not None
    engine._auto_unload_timer.cancel()


def test_zero_timeout_disables_auto_unload():
    """The default disabled timeout leaves the model resident."""
    engine = make_engine(DummyASR())
    engine.config.model_auto_unload_timeout_seconds = 0.0

    engine.register_session()
    engine.unregister_session()

    assert engine._auto_unload_timer is None


def test_startup_schedules_auto_unload(monkeypatch):
    """Opted-in startup schedules unload even before the first session."""
    import whisperlivekit.core as core
    from whisperlivekit.config import WhisperLiveKitConfig
    from whisperlivekit.core import TranscriptionEngine

    TranscriptionEngine.reset()
    monkeypatch.setattr(core, "backend_factory", lambda **kwargs: DummyASR())
    config = WhisperLiveKitConfig(
        backend="faster-whisper",
        backend_policy="localagreement",
        model_auto_unload_timeout_seconds=30.0,
        vac=False,
    )

    engine = TranscriptionEngine(config=config)

    assert engine._auto_unload_timer is not None
    engine._auto_unload_timer.cancel()


def test_default_config_disables_auto_unload():
    """Default configuration retains the current resident-model behavior."""
    from whisperlivekit.config import WhisperLiveKitConfig

    assert WhisperLiveKitConfig().model_auto_unload_timeout_seconds == 0.0


def test_stale_timer_does_not_unload_new_session():
    """A cancelled timer callback cannot unload after another session starts."""
    asr = DummyASR()
    engine = make_engine(asr)
    engine.register_session()
    engine.unregister_session()
    generation = engine._auto_unload_generation
    engine.register_session()

    engine._auto_unload_if_idle(generation)

    assert asr.unload_calls == 0
    engine.unregister_session()
    engine._auto_unload_timer.cancel()


def test_failed_session_setup_unregisters(monkeypatch):
    """A failure after model loading releases the active-session count."""
    import whisperlivekit.audio_processor as audio_processor
    from whisperlivekit.audio_processor import AudioProcessor

    engine = make_engine(DummyASR())
    engine.config.model_auto_unload_timeout_seconds = 0.0
    engine.args = SimpleNamespace()
    def invalid_pause(_value):
        """Simulate a session validation failure after registration."""
        raise ValueError("bad pause")

    monkeypatch.setattr(audio_processor, "validate_pause_segmentation_seconds", invalid_pause)

    with pytest.raises(ValueError, match="bad pause"):
        AudioProcessor(transcription_engine=engine)

    assert engine.active_sessions == 0


def test_failed_cleanup_unregisters(monkeypatch):
    """Cleanup releases registration even when a resource close fails."""
    from whisperlivekit.audio_processor import AudioProcessor

    engine = make_engine(DummyASR())
    engine.config.model_auto_unload_timeout_seconds = 0.0
    engine.register_session()
    processor = object.__new__(AudioProcessor)
    processor.models = engine
    processor._session_registered = True

    async def failed_close():
        """Simulate a failing resource close."""
        raise RuntimeError("close failed")

    monkeypatch.setattr(processor, "_cleanup_resources", failed_close)
    with pytest.raises(RuntimeError, match="close failed"):
        asyncio.run(processor.cleanup())

    assert engine.active_sessions == 0


def test_faster_whisper_reuses_ct2_cpu_weights(monkeypatch):
    """Faster-whisper reloads the same CTranslate2 object from CPU memory."""
    import whisperlivekit.local_agreement.backends as backends

    class FakeCT2:
        """Minimal CTranslate2 model with observable weight moves."""

        def __init__(self):
            self.model_is_loaded = True
            self.unload_calls = []
            self.load_calls = []

        def unload_model(self, to_cpu=False):
            """Record the move to CPU."""
            self.unload_calls.append(to_cpu)
            self.model_is_loaded = False

        def load_model(self, keep_cache=False):
            """Record the reload from the CPU cache."""
            self.load_calls.append(keep_cache)
            self.model_is_loaded = True

    monkeypatch.setattr(backends, "_clear_accelerator_memory", lambda: None)
    asr = object.__new__(backends.FasterWhisperASR)
    ct2_model = FakeCT2()
    model = SimpleNamespace(model=ct2_model)
    asr.model = model
    asr._model_lock = threading.RLock()
    asr._model_unloaded = False
    asr._last_unload_strategy = None

    result = asr.unload_model(keep_cpu_cache=True)
    assert result["cpu_cached"] is True
    assert asr.model is model
    assert ct2_model.unload_calls == [True]
    assert asr.model_status()["loaded"] is False

    asr.ensure_model_loaded()
    assert asr.model is model
    assert ct2_model.load_calls == [True]
    assert asr.model_status()["loaded"] is True


def test_dev_unload_requires_api_token():
    """The development endpoint applies the configured API token."""
    from fastapi import HTTPException

    from whisperlivekit.basic_server import create_app, unload_model
    from whisperlivekit.config import WhisperLiveKitConfig

    app = create_app(WhisperLiveKitConfig(allow_dev_unload=True, api_token="secret"))
    engine = make_engine(DummyASR())
    engine.config.allow_dev_unload = True
    app.state.transcription_engine = engine
    request = SimpleNamespace(app=app, headers={})

    with pytest.raises(HTTPException) as error:
        asyncio.run(unload_model(request))
    assert error.value.status_code == 401

    request.headers["authorization"] = "Bearer secret"
    assert asyncio.run(unload_model(request)).status_code == 200
