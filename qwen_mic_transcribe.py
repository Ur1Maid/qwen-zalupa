import time
import numpy as np
import sounddevice as sd

from qwen_asr_runner import QwenASRProcess, AdaptiveGain, float32_to_pcm16_bytes


class QwenMicTranscriber:
    def __init__(self, bus, qwen_command: list[str]) -> None:
        self.bus = bus
        self.gain = AdaptiveGain(
            target_rms=0.085,
            max_gain=18.0,
            min_gain=1.0,
            attack=0.45,
            release=0.08,
            noise_gate=0.0018,
        )
        self.runner = QwenASRProcess(
            command=qwen_command,
            source_name="mic",
            on_final_text=self._on_text_chunk,
            flush_silence_sec=0.85,
            debug_stderr=True,
        )

    def _on_text_chunk(self, source: str, text: str) -> None:
        print("\n=== MIC CHUNK ===")
        print(text)
        print("=================\n")
        self.bus.publish(source, text)

    def audio_callback(self, indata, frames, time_info, status) -> None:
        mono = np.squeeze(indata.copy()).astype(np.float32)
        if mono.ndim == 0:
            mono = np.array([mono], dtype=np.float32)

        mono = self.gain.process(mono)
        self.runner.feed_pcm16(float32_to_pcm16_bytes(mono))

    def run(self) -> None:
        self.runner.start()

        try:
            with sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="float32",
                blocksize=int(16000 * 0.08),
                callback=self.audio_callback,
            ):
                print("MIC stream started with adaptive gain")
                while True:
                    time.sleep(0.08)
        except KeyboardInterrupt:
            pass
        finally:
            self.runner.stop()
