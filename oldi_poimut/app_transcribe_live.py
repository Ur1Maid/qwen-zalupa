import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel


# =============================
# НАСТРОЙКИ
# =============================
MODEL_SIZE = "large-v3"          # tiny / base / small / medium
LANGUAGE = "ru"

LIVE_UPDATE_EVERY = 0.50          # обновление live-текста
PHRASE_TIMEOUT = 1.10             # пауза -> финализируем фразу
MIN_AUDIO_SECONDS = 0.80          # слишком короткие куски не гоняем
MAX_AUDIO_SECONDS = 10.00          # защита от слишком длинной фразы
LIVE_WINDOW_SECONDS = 3.50        # окно для live-preview

SILENCE_RMS = 0.003           # если слишком чувствительно -> 0.015 / 0.02
MAX_FINAL_LINES = 30

DEVICE = "cuda"                # если GPU для faster-whisper уже добит -> "cuda"
COMPUTE_TYPE = "float16"         # для cuda: "float16"

BEAM_SIZE_LIVE = 1
BEAM_SIZE_FINAL = 4
BEST_OF_LIVE = 1
BEST_OF_FINAL = 4


@dataclass
class AudioChunk:
    data: np.ndarray
    timestamp: float
    rms: float


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def split_words(text: str) -> list[str]:
    text = normalize_text(text)
    return text.split() if text else []


def common_prefix_words(a: list[str], b: list[str]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def looks_like_garbage(text: str) -> bool:
    text = normalize_text(text)
    if len(text) < 2:
        return True

    words = text.split()
    if not words:
        return True

    joined = "".join(ch for ch in text.lower() if ch.isalpha())
    if len(joined) >= 8:
        unique_ratio = len(set(joined)) / len(joined)
        if unique_ratio < 0.18:
            return True

    if len(words) >= 4 and len(set(words)) == 1:
        return True

    return False


class PrefixStabilizer:
    def __init__(self, confirmations: int = 2) -> None:
        self.confirmations = confirmations
        self.stable_words: list[str] = []
        self.candidate_words: list[str] = []
        self.candidate_hits: int = 0
        self.preview_words: list[str] = []

    def reset(self) -> None:
        self.stable_words = []
        self.candidate_words = []
        self.candidate_hits = 0
        self.preview_words = []

    def update(self, new_text: str) -> tuple[str, str]:
        new_words = split_words(new_text)

        stable_len = common_prefix_words(self.stable_words, new_words)
        if stable_len < len(self.stable_words):
            new_words = self.stable_words + new_words[stable_len:]

        remainder = new_words[len(self.stable_words):]
        common_candidate = common_prefix_words(self.candidate_words, remainder)

        if common_candidate > 0:
            shared = remainder[:common_candidate]

            if shared == self.candidate_words[:common_candidate]:
                self.candidate_hits += 1
            else:
                self.candidate_hits = 1

            self.candidate_words = shared

            if self.candidate_hits >= self.confirmations:
                self.stable_words.extend(self.candidate_words)
                remainder = remainder[len(self.candidate_words):]
                self.candidate_words = []
                self.candidate_hits = 0
            else:
                remainder = remainder[common_candidate:]
        else:
            self.candidate_words = remainder[:]
            self.candidate_hits = 1
            remainder = []

        self.preview_words = self.candidate_words + remainder
        stable_text = " ".join(self.stable_words).strip()
        preview_text = " ".join(self.preview_words).strip()
        return stable_text, preview_text

    def finalize(self, fallback_text: str = "") -> str:
        final_words = self.stable_words + self.preview_words
        if not final_words and fallback_text.strip():
            final_words = split_words(fallback_text)

        result = " ".join(final_words).strip()
        self.reset()
        return result


class LoopbackAudioSource:
    def __init__(self) -> None:
        self.pa = pyaudio.PyAudio()
        self.stream = None
        self.sample_rate = None
        self.channels = None
        self.device_info = None

    def find_default_loopback_device(self):
        try:
            wasapi_info = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            raise RuntimeError("WASAPI недоступен. Этот режим работает только на Windows.")

        default_output_index = wasapi_info["defaultOutputDevice"]
        default_output = self.pa.get_device_info_by_index(default_output_index)

        if default_output.get("isLoopbackDevice", False):
            return default_output

        for dev in self.pa.get_loopback_device_info_generator():
            if default_output["name"] in dev["name"]:
                return dev

        raise RuntimeError("Не удалось найти loopback-устройство для устройства вывода по умолчанию.")

    def open(self):
        self.device_info = self.find_default_loopback_device()
        self.sample_rate = int(self.device_info["defaultSampleRate"])
        self.channels = int(self.device_info["maxInputChannels"])

        if self.channels < 1:
            self.channels = 2

        self.stream = self.pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=1024,
            input_device_index=self.device_info["index"],
        )
        return self

    def read_chunk(self) -> np.ndarray:
        raw = self.stream.read(1024, exception_on_overflow=False)
        audio = np.frombuffer(raw, dtype=np.int16)

        if self.channels > 1:
            audio = audio.reshape(-1, self.channels).mean(axis=1)

        audio = audio.astype(np.float32) / 32768.0
        return audio

    def close(self):
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
        self.pa.terminate()


class RealtimeAppTranscriber:
    def __init__(self) -> None:
        self.audio_queue: queue.Queue[AudioChunk] = queue.Queue()
        self.stop_event = threading.Event()

        self.current_phrase: list[np.ndarray] = []
        self.last_voice_time: float | None = None
        self.last_live_update: float = 0.0

        self.sample_rate: int | None = None

        self.stabilizer = PrefixStabilizer(confirmations=2)
        self.stable_live_text = ""
        self.preview_live_text = ""
        self.final_lines: list[str] = []

        print("Загрузка модели...")
        self.model = WhisperModel(
            MODEL_SIZE,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
        )
        print("Модель загружена.")

    def push_audio(self, audio: np.ndarray):
        rms = float(np.sqrt(np.mean(np.square(audio))) + 1e-12)
        self.audio_queue.put(
            AudioChunk(
                data=audio,
                timestamp=time.time(),
                rms=rms,
            )
        )

    def resample_audio(self, audio: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
        if src_sr == dst_sr:
            return audio.astype(np.float32)

        duration = len(audio) / src_sr
        dst_len = int(duration * dst_sr)
        if dst_len <= 0:
            return np.array([], dtype=np.float32)

        src_t = np.linspace(0, duration, len(audio), endpoint=False)
        dst_t = np.linspace(0, duration, dst_len, endpoint=False)
        return np.interp(dst_t, src_t, audio).astype(np.float32)

    def transcribe_audio(self, audio: np.ndarray, is_final: bool) -> str:
        if self.sample_rate is None:
            return ""

        audio_16k = self.resample_audio(audio, self.sample_rate, 16000)

        if len(audio_16k) < int(16000 * MIN_AUDIO_SECONDS):
            return ""

        beam_size = BEAM_SIZE_FINAL if is_final else BEAM_SIZE_LIVE
        best_of = BEST_OF_FINAL if is_final else BEST_OF_LIVE

        segments, _ = self.model.transcribe(
            audio_16k,
            language=LANGUAGE,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=350),
            beam_size=beam_size,
            best_of=best_of,
            temperature=0.0,
            condition_on_previous_text=False,
        )

        parts = []
        for seg in segments:
            t = normalize_text(seg.text)
            if t:
                parts.append(t)

        text = normalize_text(" ".join(parts))
        if looks_like_garbage(text):
            return ""
        return text

    def get_live_window_audio(self) -> np.ndarray | None:
        if not self.current_phrase or self.sample_rate is None:
            return None

        audio = np.concatenate(self.current_phrase, axis=0)
        max_samples = int(LIVE_WINDOW_SECONDS * self.sample_rate)

        if len(audio) > max_samples:
            audio = audio[-max_samples:]

        return audio

    def update_live_text(self) -> None:
        now = time.time()
        if now - self.last_live_update < LIVE_UPDATE_EVERY:
            return

        audio = self.get_live_window_audio()
        if audio is None:
            return

        raw_text = self.transcribe_audio(audio, is_final=False)
        self.last_live_update = now

        if not raw_text:
            return

        stable, preview = self.stabilizer.update(raw_text)
        if stable != self.stable_live_text or preview != self.preview_live_text:
            self.stable_live_text = stable
            self.preview_live_text = preview
            self.render_console()

    def finalize_phrase(self) -> None:
        if not self.current_phrase:
            return

        full_audio = np.concatenate(self.current_phrase, axis=0)
        final_raw = self.transcribe_audio(full_audio, is_final=True)
        final_text = self.stabilizer.finalize(fallback_text=final_raw)
        final_text = normalize_text(final_text)

        if final_text and not looks_like_garbage(final_text):
            self.final_lines.append(final_text)
            self.final_lines = self.final_lines[-MAX_FINAL_LINES:]

        self.current_phrase.clear()
        self.last_voice_time = None
        self.stable_live_text = ""
        self.preview_live_text = ""
        self.render_console()

    def render_console(self) -> None:
        print("\033[2J\033[H", end="")
        print("=== Транскрибация звука из приложения ===\n")

        print("LIVE:")
        if self.stable_live_text and self.preview_live_text:
            print(f"{self.stable_live_text} [{self.preview_live_text}]")
        elif self.stable_live_text:
            print(self.stable_live_text)
        elif self.preview_live_text:
            print(f"[{self.preview_live_text}]")
        else:
            print("...")

        print("\nFINAL:")
        for line in self.final_lines:
            print(line)

        print("\nCtrl+C для остановки")

    def process_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                chunk = self.audio_queue.get(timeout=0.08)
            except queue.Empty:
                chunk = None

            if chunk is not None:
                is_voice = chunk.rms >= SILENCE_RMS and chunk.rms < 0.35

                if is_voice:
                    self.current_phrase.append(chunk.data)
                    self.last_voice_time = chunk.timestamp
                else:
                    if self.current_phrase:
                        self.current_phrase.append(chunk.data)

            if self.current_phrase and self.sample_rate is not None:
                self.update_live_text()

                total_samples = sum(len(x) for x in self.current_phrase)
                forced_flush_samples = int(MAX_AUDIO_SECONDS * self.sample_rate)

                if (
                    self.last_voice_time is not None
                    and time.time() - self.last_voice_time > PHRASE_TIMEOUT
                ):
                    self.finalize_phrase()
                    continue

                if total_samples >= forced_flush_samples:
                    self.finalize_phrase()

    def run(self) -> None:
        self.render_console()

        processing_thread = threading.Thread(target=self.process_loop, daemon=True)
        processing_thread.start()

        source = LoopbackAudioSource().open()
        self.sample_rate = source.sample_rate

        print(f"\nLoopback device: {source.device_info['name']}")
        print(f"Sample rate: {self.sample_rate}")
        print("Слушаю звук приложения/системы...")

        try:
            while True:
                audio = source.read_chunk()
                self.push_audio(audio)
        except KeyboardInterrupt:
            self.stop_event.set()
            self.finalize_phrase()
            print("\nОстановлено.")
        finally:
            source.close()


if __name__ == "__main__":
    RealtimeAppTranscriber().run()