from dataclasses import dataclass
from typing import Literal
import queue
import time


Source = Literal["app", "mic"]


@dataclass
class TranscriptEvent:
    source: Source
    text: str
    ts: float


class TranscriptBus:
    def __init__(self) -> None:
        self.queue: queue.Queue[TranscriptEvent] = queue.Queue()

    def publish(self, source: Source, text: str) -> None:
        text = " ".join(text.strip().split())
        if not text:
            return
        self.queue.put(TranscriptEvent(source=source, text=text, ts=time.time()))
