import queue
import threading
import time
from dataclasses import dataclass, field

from event_bus import TranscriptBus, TranscriptEvent


@dataclass
class SessionState:
    events: list[TranscriptEvent] = field(default_factory=list)
    app_context: list[str] = field(default_factory=list)
    mic_context: list[str] = field(default_factory=list)
    current_app_parts: list[str] = field(default_factory=list)
    current_mic_parts: list[str] = field(default_factory=list)
    last_app_part_ts: float | None = None
    last_mic_part_ts: float | None = None
    last_reply_ts: float | None = None


class ConversationOrchestrator:
    """
    APP/MIC context mode:
    - APP chunks accumulate into current APP phrase.
    - MIC chunks accumulate into current MIC phrase.
    - MIC has priority.
    - If new speech arrives while LLM is generating, old answer is ignored.
    """

    def __init__(
        self,
        bus: TranscriptBus,
        llm,
        app_final_pause_sec: float = 1.8,
        mic_final_pause_sec: float = 1.25,
        min_seconds_between_replies: float = 0.20,
        max_app_context: int = 10,
        max_mic_context: int = 10,
        enable_app_replies: bool = True,
        min_app_chars: int = 45,
        min_mic_chars: int = 8,
    ) -> None:
        self.bus = bus
        self.llm = llm
        self.app_final_pause_sec = app_final_pause_sec
        self.mic_final_pause_sec = mic_final_pause_sec
        self.min_seconds_between_replies = min_seconds_between_replies
        self.max_app_context = max_app_context
        self.max_mic_context = max_mic_context
        self.enable_app_replies = enable_app_replies
        self.min_app_chars = min_app_chars
        self.min_mic_chars = min_mic_chars

        self.state = SessionState()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        self.llm_queue: queue.Queue[tuple[int, str]] = queue.Queue(maxsize=1)
        self.generation_id = 0
        self.cancel_event = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._event_loop, daemon=True).start()
        threading.Thread(target=self._timer_loop, daemon=True).start()
        threading.Thread(target=self._llm_loop, daemon=True).start()

    def stop(self) -> None:
        self.stop_event.set()
        self.cancel_event.set()

    def _event_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                event = self.bus.queue.get(timeout=0.03)
            except queue.Empty:
                continue
            self._handle_event(event)

    def _handle_event(self, event: TranscriptEvent) -> None:
        text = event.text.strip()
        if not text:
            return

        with self.lock:
            self.state.events.append(event)
            self.state.events = self.state.events[-120:]

            # новая речь — старый ответ больше не актуален
            self.generation_id += 1
            self.cancel_event.set()
            self.cancel_event = threading.Event()

            if event.source == "app":
                self.state.current_app_parts.append(text)
                self.state.last_app_part_ts = event.ts
            elif event.source == "mic":
                self.state.current_mic_parts.append(text)
                self.state.last_mic_part_ts = event.ts

            while not self.llm_queue.empty():
                try:
                    self.llm_queue.get_nowait()
                except queue.Empty:
                    break

    def _timer_loop(self) -> None:
        while not self.stop_event.is_set():
            time.sleep(0.04)
            now = time.time()

            with self.lock:
                if self.state.last_reply_ts is not None:
                    if now - self.state.last_reply_ts < self.min_seconds_between_replies:
                        continue

                # MIC priority
                if self._mic_ready_locked(now):
                    current_mic = self._join_parts(self.state.current_mic_parts)
                    if len(current_mic) >= self.min_mic_chars:
                        prompt = self._build_prompt_locked("MIC", current_mic)
                        self.state.mic_context.append(current_mic)
                        self.state.mic_context = self.state.mic_context[-self.max_mic_context:]
                        self._clear_mic_locked()
                        self.state.last_reply_ts = now
                        self._enqueue_prompt_locked(prompt)
                    else:
                        self._clear_mic_locked()
                    continue

                if self.enable_app_replies and self._app_ready_locked(now):
                    current_app = self._join_parts(self.state.current_app_parts)
                    if len(current_app) >= self.min_app_chars:
                        prompt = self._build_prompt_locked("APP", current_app)
                        self.state.app_context.append(current_app)
                        self.state.app_context = self.state.app_context[-self.max_app_context:]
                        self._clear_app_locked()
                        self.state.last_reply_ts = now
                        self._enqueue_prompt_locked(prompt)
                    else:
                        # слишком короткий APP фрагмент не теряем полностью — добавляем в контекст, но не отвечаем
                        if current_app:
                            self.state.app_context.append(current_app)
                            self.state.app_context = self.state.app_context[-self.max_app_context:]
                        self._clear_app_locked()
                    continue

    def _clear_mic_locked(self) -> None:
        self.state.current_mic_parts.clear()
        self.state.last_mic_part_ts = None

    def _clear_app_locked(self) -> None:
        self.state.current_app_parts.clear()
        self.state.last_app_part_ts = None

    def _mic_ready_locked(self, now: float) -> bool:
        return (
            bool(self.state.current_mic_parts)
            and self.state.last_mic_part_ts is not None
            and now - self.state.last_mic_part_ts >= self.mic_final_pause_sec
        )

    def _app_ready_locked(self, now: float) -> bool:
        return (
            bool(self.state.current_app_parts)
            and self.state.last_app_part_ts is not None
            and now - self.state.last_app_part_ts >= self.app_final_pause_sec
        )

    def _enqueue_prompt_locked(self, prompt: str) -> None:
        req_id = self.generation_id
        while not self.llm_queue.empty():
            try:
                self.llm_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.llm_queue.put_nowait((req_id, prompt))
        except queue.Full:
            pass

    def _llm_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                req_id, prompt = self.llm_queue.get(timeout=0.03)
            except queue.Empty:
                continue

            local_cancel = self.cancel_event
            started = time.time()

            try:
                answer = self.llm.generate(prompt, cancel_event=local_cancel)
            except TypeError:
                answer = self.llm.generate(prompt)
            except Exception as e:
                answer = f"[LLM ERROR] {e}"

            elapsed = time.time() - started

            with self.lock:
                is_stale = req_id != self.generation_id or local_cancel.is_set()

            if is_stale or answer == "[CANCELLED]":
                print("\n=== LLM ANSWER CANCELLED: speech continued ===\n")
                continue

            print("\n=== LLM ANSWER ===")
            print(answer)
            print(f"[llm_time={elapsed:.2f}s]")
            print("==================\n")

    def _join_parts(self, parts: list[str]) -> str:
        text = " ".join(p.strip() for p in parts if p.strip())
        return " ".join(text.split())

    def _build_prompt_locked(self, trigger_source: str, current_phrase: str) -> str:
        app_context = " ".join(self.state.app_context[-self.max_app_context:])
        mic_context = " ".join(self.state.mic_context[-self.max_mic_context:])

        if trigger_source == "MIC":
            task = "Ответь на текущую фразу пользователя как на вопрос/реплику на интервью."
        else:
            task = "Кратко выдели смысл текущего фрагмента приложения. Не отвечай бессмысленной пунктуацией."

        return f"""
Контекст приложения ранее:
{app_context or "(нет)"}

Предыдущий текст пользователя:
{mic_context or "(нет)"}

Источник текущей фразы:
{trigger_source}

Текущая фраза:
{current_phrase}

Задача:
{task}

Ответь кратко, полезно и только на русском.
""".strip()
