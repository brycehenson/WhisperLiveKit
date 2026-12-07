import gc
import io
import logging
import math
import sys
import threading
import time
from typing import List

import numpy as np
import soundfile as sf

from whisperlivekit.model_paths import detect_model_format, resolve_model_path
from whisperlivekit.timed_objects import ASRToken
from whisperlivekit.whisper.transcribe import transcribe as whisper_transcribe

logger = logging.getLogger(__name__)
class ASRBase:
    sep = " "  # join transcribe words with this character (" " for whisper_timestamped,
              # "" for faster-whisper because it emits the spaces when needed)

    def __init__(self, lan, model_size=None, cache_dir=None, model_dir=None, lora_path=None, logfile=sys.stderr):
        self.logfile = logfile
        self.transcribe_kargs = {}
        self.lora_path = lora_path
        self._model_args = (model_size, cache_dir, model_dir)
        self._model_lock = threading.RLock()
        self._model_unloaded = False
        self._last_unload_strategy = None
        if lan == "auto":
            self.original_language = None
        else:
            self.original_language = lan
        self.model = self.load_model(model_size, cache_dir, model_dir)

    def load_model(self, model_size, cache_dir, model_dir):
        raise NotImplementedError("must be implemented in the child class")

    def transcribe(self, audio, init_prompt=""):
        raise NotImplementedError("must be implemented in the child class")

    def use_vad(self):
        raise NotImplementedError("must be implemented in the child class")

    def _reload_source_description(self):
        if self._last_unload_strategy == "move_to_cpu":
            return (
                "local model files/cache (move_to_cpu requested; no in-memory "
                "CPU copy is available for this backend)"
            )
        return "local model files/cache"


def _clear_accelerator_memory():
    gc.collect()
    try:
        import torch
    except Exception:
        torch = None
    if torch is not None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass


class WhisperASR(ASRBase):
    """Uses WhisperLiveKit's built-in Whisper implementation."""
    sep = " "

    def ensure_model_loaded(self):
        with self._model_lock:
            if self.model is None:
                started = time.perf_counter()
                self.model = self.load_model(*self._model_args)
                elapsed = time.perf_counter() - started
                logger.info("Reloaded Whisper model from local files/cache in %.2fs", elapsed)
                self._model_unloaded = False
        return self.model

    def unload_model(self):
        with self._model_lock:
            was_loaded = self.model is not None
            self.model = None
            self._model_unloaded = True
            self._last_unload_strategy = "drop"
        _clear_accelerator_memory()
        return {"loaded_before": was_loaded, "cpu_cached": False}

    def model_status(self):
        return {
            "loaded": self.model is not None,
            "unloaded": self._model_unloaded,
            "cpu_cached": False,
        }

    def load_model(self, model_size=None, cache_dir=None, model_dir=None):
        from whisperlivekit.whisper import load_model as load_whisper_model

        if model_dir is not None:
            resolved_path = resolve_model_path(model_dir)
            if resolved_path.is_dir():
                model_info = detect_model_format(resolved_path)
                if not model_info.has_pytorch:
                    raise FileNotFoundError(
                        f"No supported PyTorch checkpoint found under {resolved_path}"
                    )
            logger.debug(f"Loading Whisper model from custom path {resolved_path}")
            return load_whisper_model(str(resolved_path), lora_path=self.lora_path)

        if model_size is None:
            raise ValueError("Either model_size or model_dir must be set for WhisperASR")

        return load_whisper_model(model_size, download_root=cache_dir, lora_path=self.lora_path)

    def transcribe(self, audio, init_prompt=""):
        self.ensure_model_loaded()
        options = dict(self.transcribe_kargs)
        options.pop("vad", None)
        options.pop("vad_filter", None)
        language = self.original_language if self.original_language else None

        result = whisper_transcribe(
            self.model,
            audio,
            language=language,
            initial_prompt=init_prompt,
            condition_on_previous_text=True,
            word_timestamps=True,
            **options,
        )
        return result

    def ts_words(self, r) -> List[ASRToken]:
        """
        Converts the Whisper result to a list of ASRToken objects.
        """
        tokens = []
        for segment in r["segments"]:
            for word in segment["words"]:
                token = ASRToken(
                    word["start"],
                    word["end"],
                    word["word"],
                    probability=word.get("probability"),
                )
                tokens.append(token)
        return tokens

    def segments_end_ts(self, res) -> List[float]:
        return [segment["end"] for segment in res["segments"]]

    def use_vad(self):
        logger.warning("VAD is not currently supported for WhisperASR backend and will be ignored.")

class FasterWhisperASR(ASRBase):
    """Uses faster-whisper as the backend."""
    sep = ""

    def _ct2_model_is_loaded(self):
        if self.model is None:
            return False
        ct2_model = getattr(self.model, "model", None)
        model_is_loaded = getattr(ct2_model, "model_is_loaded", None)
        if model_is_loaded is None:
            return True
        return bool(model_is_loaded)

    def ensure_model_loaded(self):
        with self._model_lock:
            if self.model is None:
                started = time.perf_counter()
                self.model = self.load_model(*self._model_args)
                elapsed = time.perf_counter() - started
                logger.info(
                    "Reloaded %s model from %s in %.2fs",
                    self.__class__.__name__,
                    self._reload_source_description(),
                    elapsed,
                )
                self._model_unloaded = False
            elif not self._ct2_model_is_loaded():
                started = time.perf_counter()
                self.model.model.load_model(keep_cache=True)
                elapsed = time.perf_counter() - started
                logger.info(
                    "Reloaded %s CTranslate2 weights from CPU cache in %.2fs",
                    self.__class__.__name__,
                    elapsed,
                )
                self._model_unloaded = False
        return self.model

    def load_model(self, model_size=None, cache_dir=None, model_dir=None):
        from faster_whisper import WhisperModel

        if model_dir is not None:
            resolved_path = resolve_model_path(model_dir)
            logger.debug(f"Loading faster-whisper model from {resolved_path}. "
                         f"model_size and cache_dir parameters are not used.")
            model_size_or_path = str(resolved_path)
        elif model_size is not None:
            model_size_or_path = model_size
        else:
            raise ValueError("Either model_size or model_dir must be set")
        device = "auto" # Allow CTranslate2 to decide available device
        compute_type = "auto" # Allow CTranslate2 to decide faster compute type

        model = WhisperModel(
            model_size_or_path,
            device=device,
            compute_type=compute_type,
            download_root=cache_dir,
        )
        return model

    def unload_model(self, keep_cpu_cache: bool = True):
        with self._model_lock:
            was_loaded = self._ct2_model_is_loaded()
            if keep_cpu_cache and self.model is not None:
                ct2_model = getattr(self.model, "model", None)
                unload_model = getattr(ct2_model, "unload_model", None)
                if unload_model is not None:
                    unload_model(to_cpu=True)
                else:
                    self.model = None
                    keep_cpu_cache = False
            else:
                self.model = None
            self._model_unloaded = True
            self._last_unload_strategy = "move_to_cpu" if keep_cpu_cache else "drop"
        _clear_accelerator_memory()
        return {
            "loaded_before": was_loaded,
            "cpu_cached": keep_cpu_cache and self.model is not None,
            "ct2_cpu_cached": keep_cpu_cache and self.model is not None,
        }

    def model_status(self):
        ct2_cpu_cached = self.model is not None and not self._ct2_model_is_loaded()
        return {
            "loaded": self._ct2_model_is_loaded(),
            "unloaded": self._model_unloaded,
            "cpu_cached": ct2_cpu_cached,
            "ct2_cpu_cached": ct2_cpu_cached,
        }

    def _reload_source_description(self):
        if self.model is not None and not self._ct2_model_is_loaded():
            return "CTranslate2 CPU weight cache"
        return super()._reload_source_description()

    def transcribe(self, audio: np.ndarray, init_prompt: str = "", beam_size: int = 5) -> list:
        """Transcribe audio with a beam count selected for this call.

        Args:
            audio: Mono audio samples, shape (samples,), at 16 kHz.
            init_prompt: Text context for recognition.
            beam_size: Positive search beam count.

        Returns:
            Faster Whisper segment objects.

        Example:
            ``asr.transcribe(audio, beam_size=3)``
        """
        self.ensure_model_loaded()
        segments, info = self.model.transcribe(
            audio,
            language=self.original_language,
            initial_prompt=init_prompt,
            beam_size=beam_size,
            word_timestamps=True,
            condition_on_previous_text=True,
            **self.transcribe_kargs,
        )
        return list(segments)

    def ts_words(self, segments) -> List[ASRToken]:
        tokens = []
        for segment in segments:
            if segment.no_speech_prob > 0.9:
                continue
            for word in segment.words:
                token = ASRToken(word.start, word.end, word.word, probability=word.probability)
                tokens.append(token)
        return tokens

    def segments_end_ts(self, segments) -> List[float]:
        return [segment.end for segment in segments]

    def use_vad(self):
        self.transcribe_kargs["vad_filter"] = True

class MLXWhisper(ASRBase):
    """
    Uses MLX Whisper optimized for Apple Silicon.
    """
    sep = ""

    def load_model(self, model_size=None, cache_dir=None, model_dir=None):
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder, transcribe

        if model_dir is not None:
            resolved_path = resolve_model_path(model_dir)
            logger.debug(f"Loading MLX Whisper model from {resolved_path}. model_size parameter is not used.")
            model_size_or_path = str(resolved_path)
        elif model_size is not None:
            model_size_or_path = self.translate_model_name(model_size)
            logger.debug(f"Loading whisper model {model_size}. You use mlx whisper, so {model_size_or_path} will be used.")
        else:
            raise ValueError("Either model_size or model_dir must be set")

        self.model_size_or_path = model_size_or_path
        dtype = mx.float16
        ModelHolder.get_model(model_size_or_path, dtype)
        return transcribe

    def translate_model_name(self, model_name):
        from whisperlivekit.model_mapping import MLX_MODEL_MAPPING
        mlx_model_path = MLX_MODEL_MAPPING.get(model_name)
        if mlx_model_path:
            return mlx_model_path
        else:
            raise ValueError(f"Model name '{model_name}' is not recognized or not supported.")

    def transcribe(self, audio, init_prompt=""):
        if self.transcribe_kargs:
            logger.warning("Transcribe kwargs (vad, task) are not compatible with MLX Whisper and will be ignored.")
        segments = self.model(
            audio,
            language=self.original_language,
            initial_prompt=init_prompt,
            word_timestamps=True,
            condition_on_previous_text=True,
            path_or_hf_repo=self.model_size_or_path,
        )
        return segments.get("segments", [])

    def ts_words(self, segments) -> List[ASRToken]:
        tokens = []
        for segment in segments:
            if segment.get("no_speech_prob", 0) > 0.9:
                continue
            for word in segment.get("words", []):
                token = ASRToken(word["start"], word["end"], word["word"])
                tokens.append(token)
        return tokens

    def segments_end_ts(self, res) -> List[float]:
        return [s["end"] for s in res]

    def use_vad(self):
        self.transcribe_kargs["vad_filter"] = True


class OpenaiApiASR(ASRBase):
    """Uses OpenAI's Whisper API for transcription."""
    def __init__(self, lan=None, temperature=0, logfile=sys.stderr):
        self.logfile = logfile
        self.transcribe_kargs = {}
        self.modelname = "whisper-1"
        self.original_language = None if lan == "auto" else lan
        self.response_format = "verbose_json"
        self.temperature = temperature
        self.load_model()
        self.use_vad_opt = False
        self.direct_english_translation = False
        self.task = "transcribe"

    def load_model(self, *args, **kwargs):
        from openai import OpenAI
        self.client = OpenAI()
        self.transcribed_seconds = 0

    def ts_words(self, segments) -> List[ASRToken]:
        """
        Converts OpenAI API response words into ASRToken objects while
        optionally skipping words that fall into no-speech segments.
        Translation responses have no word-level timestamps, so we fall
        back to segment-level tokens in that case.
        """
        no_speech_segments = []
        if self.use_vad_opt:
            for segment in segments.segments:
                if segment.no_speech_prob > 0.8:
                    no_speech_segments.append((segment.start, segment.end))
        words = getattr(segments, "words", None)
        if words is None:
            return [
                ASRToken(segment.start, segment.end, segment.text)
                for segment in segments.segments
                if not self.use_vad_opt or segment.no_speech_prob <= 0.8
            ]
        tokens = []
        for word in words:
            start = word.start
            end = word.end
            if any(s[0] <= start <= s[1] for s in no_speech_segments):
                continue
            tokens.append(ASRToken(start, end, word.word))
        return tokens

    def segments_end_ts(self, res) -> List[float]:
        words = getattr(res, "words", None)
        if words is None:
            return [s.end for s in res.segments]
        return [s.end for s in words]

    def transcribe(self, audio_data, prompt=None, *args, **kwargs):
        prompt = prompt or kwargs.get("init_prompt")
        buffer = io.BytesIO()
        buffer.name = "temp.wav"
        sf.write(buffer, audio_data, samplerate=16000, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        self.transcribed_seconds += math.ceil(len(audio_data) / 16000)
        task = self.transcribe_kargs.get("task", self.task)
        params = {
            "model": self.modelname,
            "file": buffer,
            "response_format": self.response_format,
            "temperature": self.temperature,
        }
        if task != "translate":
            params["timestamp_granularities"] = ["word", "segment"]
            if not self.direct_english_translation and self.original_language:
                params["language"] = self.original_language
        if prompt:
            params["prompt"] = prompt
        proc = self.client.audio.translations if task == "translate" else self.client.audio.transcriptions
        transcript = proc.create(**params)
        logger.debug(f"OpenAI API processed accumulated {self.transcribed_seconds} seconds")
        return transcript

    def use_vad(self):
        self.use_vad_opt = True
