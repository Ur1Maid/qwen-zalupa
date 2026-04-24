import numpy as np
import pyaudiowpatch as pyaudio

from qwen_asr_runner import (
    QwenASRProcess,
    AdaptiveGain,
    resample_to_16k_mono,
    float32_to_pcm16_bytes,
)


class LoopbackAudioSource:
    def __init__(self) -> None:
        self.pa = pyaudio.PyAudio()
        self.stream = None
        self.sample_rate = None
        self.channels = None
        self.device_info = None

    def find_default_loopback_device(self):
        wasapi_info = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_output_index = wasapi_info["defaultOutputDevice"]
        default_output = self.pa.get_device_info_by_index(default_output_index)

        if default_output.get("isLoopbackDevice", False):
            return default_output

        for dev in self.pa.get_loopback_device_info_generator():
            if default_output["name"] in dev["name"]:
                return dev

        raise RuntimeError("Не удалось найти loopback-устройство.")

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
            frames_per_buffer=768,
            input_device_index=self.device_info["index"],
        )
        return self

    def read_chunk(self) -> np.ndarray:
        raw = self.stream.read(768, exception_on_overflow=False)
        audio = np.frombuffer(raw, dtype=np.int16)

        if self.channels > 1:
            audio = audio.reshape(-1, self.channels).mean(axis=1)

        return audio.astype(np.float32) / 32768.0

    def close(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.pa.terminate()


class QwenAppTranscriber:
    def __init__(self, bus, qwen_command: list[str]) -> None:
        self.bus = bus
        self.gain = AdaptiveGain(
            target_rms=0.070,
            max_gain=10.0,
            min_gain=1.0,
            attack=0.30,
            release=0.07,
            noise_gate=0.0025,
        )
        self.runner = QwenASRProcess(
            command=qwen_command,
            source_name="app",
            on_final_text=self._on_text_chunk,
            flush_silence_sec=1.05,
            debug_stderr=True,
        )

    def _on_text_chunk(self, source: str, text: str) -> None:
        print("\n=== APP CHUNK ===")
        print(text)
        print("=================\n")
        self.bus.publish(source, text)

    def run(self) -> None:
        self.runner.start()
        source = LoopbackAudioSource().open()

        print(f"APP loopback: {source.device_info['name']}")
        print(f"APP sample rate: {source.sample_rate}")
        print("APP adaptive gain enabled")

        try:
            while True:
                chunk = source.read_chunk()
                chunk = self.gain.process(chunk)
                chunk16 = resample_to_16k_mono(chunk, source.sample_rate)
                if len(chunk16) == 0:
                    continue
                self.runner.feed_pcm16(float32_to_pcm16_bytes(chunk16))
        except KeyboardInterrupt:
            pass
        finally:
            source.close()
            self.runner.stop()
