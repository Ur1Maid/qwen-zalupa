import re
import requests


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1/chat/completions",
        model: str = "gpt-3.5-turbo",
        api_key: str = "no-key",
        timeout: int = 45,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _strip_think(self, text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<think>.*", "", text, flags=re.DOTALL | re.IGNORECASE)
        return text.strip()

    def _clean_answer(self, text: str) -> str:
        text = self._strip_think(str(text or ""))

        # убираем явный мусор от шаблона/частичных токенов
        text = text.replace("```", " ").replace("`", " ")
        text = text.replace("\\r", " ").replace("\\n", " ")
        text = " ".join(text.split())

        # если ответ состоит только из пунктуации/мусора — считаем пустым
        meaningful = re.sub(r"[^A-Za-zА-Яа-яЁё0-9]+", "", text)
        if len(meaningful) < 2:
            return ""

        return text.strip()

    def generate(self, prompt: str, cancel_event=None) -> str:
        # ВАЖНО: stream=False. С твоей Qwen/llama-server streaming отдавал мусор вроде `, Ð и пустые content.
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты ассистент на интервью. Отвечай только финальным ответом на русском. "
                        "Без reasoning, без chain-of-thought, без <think>. "
                        "Если контекст неполный, дай краткую полезную формулировку."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.05,
            "max_tokens": 96,
            "stream": False,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        if cancel_event is not None and cancel_event.is_set():
            return "[CANCELLED]"

        r = requests.post(self.base_url, headers=headers, json=payload, timeout=self.timeout)
        r.raise_for_status()

        if cancel_event is not None and cancel_event.is_set():
            return "[CANCELLED]"

        data = r.json()

        try:
            msg = data["choices"][0]["message"]
        except Exception:
            return f"[BAD LLM RESPONSE] {data}"

        # 1. Нормальный OpenAI-compatible content
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )

        answer = self._clean_answer(content)
        if answer:
            return answer

        # 2. Иногда llama.cpp/Qwen кладет thinking/reasoning отдельно.
        # Не показываем reasoning как есть, но попробуем вытащить финальный текст после </think>.
        for key in ("reasoning_content", "reasoning"):
            raw = msg.get(key, "")
            if raw:
                raw = str(raw)
                if "</think>" in raw:
                    raw = raw.split("</think>", 1)[-1]
                answer = self._clean_answer(raw)
                if answer:
                    return answer

        return "[EMPTY FINAL ANSWER]"
