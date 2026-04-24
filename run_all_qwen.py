import os
import threading
import time

from event_bus import TranscriptBus
from orchestrator import ConversationOrchestrator
from llm_adapter import OpenAICompatibleLLM
from qwen_app_transcribe import QwenAppTranscriber
from qwen_mic_transcribe import QwenMicTranscriber


ASR_MODEL_NAME = "qwen3-asr-0.6b"


def main():
    bus = TranscriptBus()

    llm = OpenAICompatibleLLM(
        base_url="http://127.0.0.1:8000/v1/chat/completions",
        model="gpt-3.5-turbo",
        api_key="no-key",
        timeout=45,
    )

    orch = ConversationOrchestrator(
        bus=bus,
        llm=llm,
        app_final_pause_sec=1.8,
        mic_final_pause_sec=1.25,
        min_seconds_between_replies=0.20,
        max_app_context=10,
        max_mic_context=10,
        enable_app_replies=True,
        min_app_chars=45,
        min_mic_chars=8,
    )
    orch.start()

    qwen_cmd = [
        "wsl",
        "/mnt/d/workplace/interview_helper/qwen-asr/qwen_asr",
        "-d", f"/mnt/d/workplace/interview_helper/qwen-asr/{ASR_MODEL_NAME}",
        "--stdin",
        "--stream",
        "--skip-silence",
    ]

    print(f"Using ASR model: {ASR_MODEL_NAME}")

    app_asr = QwenAppTranscriber(bus=bus, qwen_command=qwen_cmd)
    mic_asr = QwenMicTranscriber(bus=bus, qwen_command=qwen_cmd)

    t1 = threading.Thread(target=app_asr.run, daemon=True)
    t2 = threading.Thread(target=mic_asr.run, daemon=True)

    t1.start()
    t2.start()

    print("QWEN-ASR 0.6B FIXED mode started")
    print("If log shows qwen3-asr-1.7b, you are running an old file.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        orch.stop()
        print("Stopped.")


if __name__ == "__main__":
    main()
