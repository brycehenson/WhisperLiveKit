"""Tests for speech-driven adaptive beams and LocalAgreement sessions."""

import unittest
from types import SimpleNamespace

import numpy as np

from whisperlivekit.adaptive_beams import AdaptiveBeamController
from whisperlivekit.config import WhisperLiveKitConfig
from whisperlivekit.core import online_factory
from whisperlivekit.local_agreement.backends import FasterWhisperASR
from whisperlivekit.local_agreement.online_asr import OnlineASRProcessor
from whisperlivekit.parse_args import parse_args
from whisperlivekit.session_asr_proxy import SessionASRProxy
from whisperlivekit.simul_whisper.config import AlignAttConfig
from whisperlivekit.simul_whisper.simul_whisper import AlignAtt


class AdaptiveBeamsTests(unittest.TestCase):
    """Exercise beam feedback and session isolation without model weights."""

    def test_controller_changes_one_beam_after_sustained_speech_lag(self):
        """Sustained lag lowers beams; headroom raises them gradually."""
        controller = AdaptiveBeamController(1, 5, 2.0, 5)
        self.assertEqual([controller.observe(4.0, float(i)) for i in range(1, 5)],
                         [5, 5, 5, 4])
        self.assertEqual(controller.current_beams, 4)
        for i in range(5, 40):
            controller.observe(4.0, float(i))
        self.assertEqual(controller.current_beams, 1)
        for i in range(40, 100):
            controller.observe(0.1, float(i))
        self.assertEqual(controller.current_beams, 5)

    def test_adaptive_cli_preserves_local_agreement_policy(self):
        """Compose-style adaptive flags select LocalAgreement Faster Whisper."""
        config = parse_args([
            "--beams=adaptive", "--adaptive-beams-min=1",
            "--adaptive-beams-max=5", "--adaptive-beams-target-latency=2.0",
            "--backend-policy=localagreement", "--backend=faster-whisper",
        ])
        self.assertEqual(config.beams, "adaptive")
        self.assertEqual(config.backend_policy, "localagreement")
        with self.assertRaisesRegex(ValueError, "automatic decoder"):
            WhisperLiveKitConfig(beams="adaptive", decoder_type="greedy")
        with self.assertRaisesRegex(ValueError, "require VAC"):
            WhisperLiveKitConfig(beams="adaptive", vac=False)
        with self.assertRaisesRegex(ValueError, "LocalAgreement with faster-whisper"):
            WhisperLiveKitConfig(
                beams="adaptive", backend_policy="localagreement", backend="mlx-whisper"
            )

    def test_fixed_beams_are_parsed_for_local_agreement(self):
        """An explicit beam count survives CLI parsing for LocalAgreement."""
        config = parse_args([
            "--beams=3", "--backend-policy=localagreement", "--backend=faster-whisper",
        ])
        self.assertEqual(config.beams, 3)
        self.assertIsNone(parse_args([
            "--backend-policy=localagreement", "--backend=faster-whisper",
        ]).beams)
        with self.assertRaisesRegex(ValueError, "require faster-whisper"):
            WhisperLiveKitConfig(
                beams=3, backend_policy="localagreement", backend="mlx-whisper"
            )

    def test_controller_holds_beams_inside_latency_band(self):
        """Small delay variation does not make the beam count oscillate."""
        controller = AdaptiveBeamController(1, 5, 2.0, 3)
        for index in range(1, 41):
            lag_s = 1.9 if index % 2 else 2.1
            self.assertEqual(controller.observe(lag_s, float(index)), 3)

    def test_faster_whisper_receives_beams_per_call(self):
        """A beam update changes the next call without replacing model weights."""
        requested_beams = []

        def fake_transcribe(_audio, **kwargs):
            """Record decoding options from the Faster Whisper adapter."""
            requested_beams.append(kwargs["beam_size"])
            return iter(()), None

        backend = object.__new__(FasterWhisperASR)
        backend.model = SimpleNamespace(transcribe=fake_transcribe)
        backend.ensure_model_loaded = lambda: backend.model
        backend.original_language = "en"
        backend.transcribe_kargs = {}
        backend.sep = ""
        backend.tokenizer = None
        backend.confidence_validation = False
        backend.buffer_trimming = "segment"
        backend.buffer_trimming_sec = 15.0
        session = OnlineASRProcessor(SessionASRProxy(backend))
        session.insert_audio_chunk(np.zeros(1600, dtype=np.float32))
        session.set_beam_size(5)
        session.process_iter()
        session.set_beam_size(3)
        session.process_iter()
        other_session = OnlineASRProcessor(SessionASRProxy(backend))
        other_session.insert_audio_chunk(np.zeros(1600, dtype=np.float32))
        other_session.set_beam_size(1)
        other_session.process_iter()
        self.assertEqual(requested_beams, [5, 3, 1])
        self.assertEqual(session.beam_size, 3)
        self.assertEqual(session.get_audio_buffer_end_time(), 0.1)

        fixed = online_factory(
            SimpleNamespace(
                backend="faster-whisper", backend_policy="localagreement", beams=3,
            ),
            backend,
        )
        fixed.insert_audio_chunk(np.zeros(1600, dtype=np.float32))
        fixed.process_iter()
        self.assertEqual(requested_beams[-1], 3)
        self.assertEqual(fixed.beam_size, 3)

        default = online_factory(
            SimpleNamespace(
                backend="faster-whisper", backend_policy="localagreement", beams=None,
            ),
            backend,
        )
        default.insert_audio_chunk(np.zeros(1600, dtype=np.float32))
        default.process_iter()
        self.assertEqual(requested_beams[-1], 5)
        self.assertIsNone(default.beam_size)

    def test_simul_decoder_changes_in_place(self):
        """SimulStreaming retains its audio and token prefix across beam changes."""
        decoder = object.__new__(AlignAtt)
        decoder.cfg = AlignAttConfig(beam_size=1, decoder_type="greedy")
        state = SimpleNamespace(
            tokens=[np.array([[1, 2]]), np.array([[3, 4]])],
            segments=["audio"], context="context", global_time_offset=4.0,
            clean_cache=lambda: None,
        )
        decoder.state = state
        decoder._make_new_tokens_tensor = lambda values: np.tile(
            np.array([values]), (decoder.cfg.beam_size, 1)
        )
        decoder._configure_token_decoder = lambda: None
        decoder.set_beam_size(4)
        self.assertEqual(state.tokens[1].shape, (4, 2))
        self.assertEqual(state.segments, ["audio"])
        self.assertEqual(state.global_time_offset, 4.0)
        decoder.set_beam_size(1)
        self.assertEqual(decoder.cfg.decoder_type, "greedy")


if __name__ == "__main__":
    unittest.main()
