import codecs
import re
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np


class AdaptiveGain:
    def __init__(
        self,
        target_rms: float = 0.075,
        max_gain: float = 14.0,
        min_gain: float = 1.0,
        attack: float = 0.30,
        release: float = 0.06,
        noise_gate: float = 0.0025,
    ) -> None:
        self.target_rms = target_rms
        self.max_gain = max_gain
        self.min_gain = min_gain
        self.attack = attack
        self.release = release
        self.noise_gate = noise_gate
        self.gain = 1.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) == 0:
            return audio.astype(np.float32)

        audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        rms = float(np.sqrt(np.mean(np.square(audio))) + 1e-9)

        if rms < self.noise_gate:
            return np.zeros_like(audio, dtype=np.float32)

        desired = self.target_rms / rms
        desired = max(self.min_gain, min(self.max_gain, desired))

        alpha = self.attack if desired > self.gain else self.release
        self.gain = (1.0 - alpha) * self.gain + alpha * desired

        out = audio * self.gain
        out = np.tanh(out * 1.15) / 1.15
        return np.clip(out, -1.0, 1.0).astype(np.float32)


class QwenASRProcess:
    def __init__(
        self,
        command: list[str],
        source_name: str,
        on_final_text: Callable[[str, str], None],
        flush_silence_sec: float = 0.85,
        debug_stderr: bool = True,
    ) -> None:
        self.command = command
        self.source_name = source_name
        self.on_final_text = on_final_text
        self.flush_silence_sec = flush_silence_sec
        self.debug_stderr = debug_stderr

        self.proc: Optional[subprocess.Popen] = None
        self.stop_flag = False

        self.buffer_lock = threading.Lock()
        self.current_text = ""
        self.last_stdout_ts = 0.0

    def start(self) -> None:
        print(f"[{self.source_name}] starting qwen_asr:")
        print(" ".join(self.command))

        self.proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        threading.Thread(target=self._stdout_loop, daemon=True).start()
        threading.Thread(target=self._flush_loop, daemon=True).start()
        threading.Thread(target=self._stderr_loop, daemon=True).start()

    def stop(self) -> None:
        self.stop_flag = True
        try:
            if self.proc and self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass

    def feed_pcm16(self, pcm16_bytes: bytes) -> None:
        if not self.proc or not self.proc.stdin:
            return
        try:
            self.proc.stdin.write(pcm16_bytes)
            self.proc.stdin.flush()
        except Exception:
            pass

    def _stdout_loop(self) -> None:
        if not self.proc or not self.proc.stdout:
            return

        decoder = codecs.getincrementaldecoder("utf-8")()

        while not self.stop_flag:
            chunk = self.proc.stdout.read(256)
            if not chunk:
                time.sleep(0.003)
                continue

            text = decoder.decode(chunk, final=False)
            if not text:
                continue

            print(text, end="", flush=True)

            with self.buffer_lock:
                self.current_text += text
                self.last_stdout_ts = time.time()

    def _stderr_loop(self) -> None:
        if not self.proc or not self.proc.stderr:
            return

        while not self.stop_flag:
            line = self.proc.stderr.readline()
            if not line:
                time.sleep(0.02)
                continue
            if self.debug_stderr:
                print(f"[{self.source_name} stderr] {line.decode(errors='ignore').rstrip()}")

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\[[^\]]*\]", " ", text)
        text = text.replace("\r", " ").replace("\n", " ")
        text = " ".join(text.split())
        return text.strip()

    def _flush_loop(self) -> None:
        while not self.stop_flag:
            time.sleep(0.05)

            with self.buffer_lock:
                text = self._clean_text(self.current_text)
                if not text:
                    continue
                if time.time() - self.last_stdout_ts < self.flush_silence_sec:
                    continue
                self.current_text = ""

            self.on_final_text(self.source_name, text)


def float32_to_pcm16_bytes(audio_f32: np.ndarray) -> bytes:
    audio_f32 = np.nan_to_num(audio_f32, nan=0.0, posinf=0.0, neginf=0.0)
    audio_f32 = np.clip(audio_f32, -1.0, 1.0)
    audio_i16 = (audio_f32 * 32767.0).astype(np.int16)
    return audio_i16.tobytes()


def resample_to_16k_mono(audio: np.ndarray, src_sr: int) -> np.ndarray:
    dst_sr = 16000
    if src_sr == dst_sr:
        return audio.astype(np.float32)

    duration = len(audio) / src_sr
    dst_len = int(duration * dst_sr)
    if dst_len <= 0:
        return np.array([], dtype=np.float32)

    src_t = np.linspace(0, duration, len(audio), endpoint=False)
    dst_t = np.linspace(0, duration, dst_len, endpoint=False)
    return np.interp(dst_t, src_t, audio).astype(np.float32)
