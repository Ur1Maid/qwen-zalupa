import queue
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


# =============================
# СБАЛАНСИРОВАННЫЕ ПАРАМЕТРЫ
# =============================
MODEL_SIZE = "large-v3"
LANGUAGE = "ru"
SAMPLE_RATE = 16000
CHANNELS = 1

BLOCK_DURATION = 0.20
LIVE_UPDATE_EVERY = 0.50
PHRASE_TIMEOUT = 1.05
MIN_AUDIO_SECONDS = 0.80
MAX_AUDIO_SECONDS = 8.00
LIVE_WINDOW_SECONDS = 3.20
SILENCE_RMS = 0.0003

DEVICE = "cuda"                   # если CUDA/cuDNN еще не добиты -> "cpu"
COMPUTE_TYPE = "float16"          # для CPU: "int8"

BEAM_SIZE = 1
BEST_OF = 1
TEMPERATURE = 0.0
CONDITION_ON_PREVIOUS_TEXT = False
VAD_MIN_SILENCE_MS = 350

STABILITY_CONFIRMATIONS = 2
MAX_FINAL_LINES = 30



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


class PrefixStabilizer:
    """
    Идея:
    - stable_words: уже подтвержденный префикс
    - candidate_words: слова-кандидаты, которые стали общими
    - candidate_hits: сколько обновлений подряд этот кандидат повторился
    - preview_words: текущий нестабильный хвост
    """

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

        # уже стабильный префикс не должен откатываться
        stable_len = common_prefix_words(self.stable_words, new_words)
        if stable_len < len(self.stable_words):
            # если модель "передумала", держим уже подтвержденный префикс
            new_words = self.stable_words + new_words[stable_len:]

        remainder = new_words[len(self.stable_words):]

        # сравниваем с предыдущим кандидатом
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

        text = " ".join(final_words).strip()
        self.reset()
        return text


class RealtimeTranscriber:
    def __init__(self) -> None:
        self.audio_queue: queue.Queue[AudioChunk] = queue.Queue()
        self.stop_event = threading.Event()

        self.current_phrase: list[np.ndarray] = []
        self.last_voice_time: float | None = None
        self.last_live_update: float = 0.0

        self.stabilizer = PrefixStabilizer(confirmations=STABILITY_CONFIRMATIONS)
        self.last_raw_live_text: str = ""

        self.stable_live_text: str = ""
        self.preview_live_text: str = ""
        self.final_lines: list[str] = []

        print("Загрузка модели...")
        self.model = WhisperModel(
            MODEL_SIZE,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
        )
        print("Модель загружена.")

    def audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[audio status] {status}", file=sys.stderr)

        mono = np.squeeze(indata.copy())
        if mono.ndim == 0:
            mono = np.array([mono], dtype=np.float32)

        rms = float(np.sqrt(np.mean(np.square(mono))) + 1e-12)

        self.audio_queue.put(
            AudioChunk(
                data=mono.astype(np.float32),
                timestamp=time.time(),
                rms=rms,
            )
        )

    def transcribe_audio(self, audio: np.ndarray) -> str:
        if len(audio) < int(SAMPLE_RATE * MIN_AUDIO_SECONDS):
            return ""

        segments, _ = self.model.transcribe(
            audio,
            language=LANGUAGE,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=VAD_MIN_SILENCE_MS),
            beam_size=BEAM_SIZE,
            best_of=BEST_OF,
            temperature=TEMPERATURE,
            condition_on_previous_text=CONDITION_ON_PREVIOUS_TEXT,
        )

        parts = []
        for seg in segments:
            text = normalize_text(seg.text)
            if text:
                parts.append(text)

        return normalize_text(" ".join(parts))

    def get_live_window_audio(self) -> np.ndarray | None:
        if not self.current_phrase:
            return None

        audio = np.concatenate(self.current_phrase, axis=0)
        max_samples = int(LIVE_WINDOW_SECONDS * SAMPLE_RATE)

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

        raw_text = self.transcribe_audio(audio)
        self.last_live_update = now

        if not raw_text:
            return

        self.last_raw_live_text = raw_text
        stable, preview = self.stabilizer.update(raw_text)

        changed = (stable != self.stable_live_text) or (preview != self.preview_live_text)
        if changed:
            self.stable_live_text = stable
            self.preview_live_text = preview
            self.render_console()

    def finalize_phrase(self) -> None:
        if not self.current_phrase:
            return

        full_audio = np.concatenate(self.current_phrase, axis=0)
        final_raw = self.transcribe_audio(full_audio)

        final_text = self.stabilizer.finalize(fallback_text=final_raw)
        final_text = normalize_text(final_text)

        if final_text:
            self.final_lines.append(final_text)
            self.final_lines = self.final_lines[-MAX_FINAL_LINES:]

        self.current_phrase.clear()
        self.last_voice_time = None
        self.last_raw_live_text = ""
        self.stable_live_text = ""
        self.preview_live_text = ""
        self.render_console()

    def render_console(self) -> None:
        print("\033[2J\033[H", end="")
        print("=== Транскрибация микрофона ===\n")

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
        forced_flush_samples = int(MAX_AUDIO_SECONDS * SAMPLE_RATE)

        while not self.stop_event.is_set():
            got_chunk = False

            try:
                chunk = self.audio_queue.get(timeout=0.08)
                got_chunk = True
            except queue.Empty:
                chunk = None

            if got_chunk and chunk is not None:
                is_voice = chunk.rms >= SILENCE_RMS

                if is_voice:
                    self.current_phrase.append(chunk.data)
                    self.last_voice_time = chunk.timestamp
                else:
                    if self.current_phrase:
                        self.current_phrase.append(chunk.data)

            if self.current_phrase:
                self.update_live_text()

                total_samples = sum(len(x) for x in self.current_phrase)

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

        blocksize = int(SAMPLE_RATE * BLOCK_DURATION)
        processing_thread = threading.Thread(target=self.process_loop, daemon=True)
        processing_thread.start()

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=blocksize,
                callback=self.audio_callback,
            ):
                print("\nСлушаю микрофон...")
                while True:
                    time.sleep(0.2)

        except KeyboardInterrupt:
            self.stop_event.set()
            self.finalize_phrase()
            print("\nОстановлено.")
        except Exception as e:
            self.stop_event.set()
            print(f"\nОшибка: {e}")


if __name__ == "__main__":
    RealtimeTranscriber().run()