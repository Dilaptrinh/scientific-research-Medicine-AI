import http.client
import json
import os
from typing import Any, Callable
from urllib import error, request


DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_TOKENS = 2048
CHAT_COMPLETIONS_URL = "https://api.deepseek.com/chat/completions"


class DeepSeekChatService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self._api_key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not self._api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Add it to the local environment."
            )
        self._model = (
            model or os.getenv("DEEPSEEK_MODEL") or DEFAULT_MODEL
        ).strip()
        try:
            self._timeout = timeout or int(
                os.getenv("DEEPSEEK_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS))
            )
            self._max_tokens = max_tokens or int(
                os.getenv("DEEPSEEK_MAX_TOKENS", str(DEFAULT_MAX_TOKENS))
            )
        except ValueError as exc:
            raise RuntimeError(
                "DEEPSEEK_TIMEOUT and DEEPSEEK_MAX_TOKENS must be integers."
            ) from exc
        if self._timeout < 1:
            raise RuntimeError("DEEPSEEK_TIMEOUT must be greater than zero.")
        if self._max_tokens < 1:
            raise RuntimeError("DEEPSEEK_MAX_TOKENS must be greater than zero.")

    @property
    def model(self) -> str:
        return self._model

    def generate_from_context(
        self,
        question: str,
        context: str,
        history: list[dict[str, Any]] | None = None,
        additional_instruction: str | None = None,
        on_request: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if not context.strip():
            raise ValueError("RAG context must not be empty.")

        system_text = (
            "Bạn là trợ lý thông tin thuốc, đang trò chuyện với người dùng phổ "
            "thông. Hãy trả lời tự nhiên bằng tiếng Việt dễ hiểu, chỉ dựa trên "
            "thông tin được cung cấp; không tự nhận diện lại ảnh và không bịa "
            "thông tin ngoài ngữ cảnh. Không nhắc tên phần mềm, mô hình, cách "
            "tìm kiếm, quy trình nội bộ hay định dạng tệp; tránh các thuật ngữ "
            "CNTT như RAG, CSV, YOLO. Nếu cần nói về giới hạn, diễn đạt đơn giản "
            "như “Thông tin mình tra cứu được hiện chưa ghi nhận...”. Trình bày "
            "bằng đoạn ngắn hoặc gạch đầu dòng khi cần; ưu tiên trả lời thẳng "
            "câu hỏi và giữ câu trả lời ngắn. Chỉ nêu thuốc khi thông tin được "
            "cung cấp ghi nhận công dụng phù hợp với câu hỏi. Không liệt kê "
            "thuốc chỉ vì triệu chứng xuất hiện trong mục tác dụng phụ; chỉ "
            "nhắc tên thuốc đó khi người dùng hỏi về thuốc hoặc cần cảnh báo "
            "cho đúng thuốc họ đang dùng. In đậm tên thuốc và cảnh báo quan "
            "trọng; nếu thông tin không đủ, nói rõ giới hạn bằng lời dễ hiểu "
            "và hỏi một câu ngắn để làm rõ."
        )
        if additional_instruction:
            system_text += "\n" + additional_instruction

        user_content = (
            f"Câu hỏi của người dùng: {question}\n\n"
            "Kết quả từ các hệ thống RAG local (hãy chỉ dùng thông tin này, "
            "không tự đoán thêm):\n"
            f"{context}"
        )
        return self._generate_response(
            system_text,
            history,
            user_content,
            on_request,
        )

    def generate_general_response(
        self,
        question: str,
        history: list[dict[str, Any]] | None = None,
    ) -> str:
        if not question.strip():
            raise ValueError("Question must not be empty.")

        system_text = (
            "Bạn là trợ lý trò chuyện hữu ích, trả lời bằng tiếng Việt tự nhiên "
            "và dễ hiểu. Hỗ trợ câu hỏi đời thường, học tập và công nghệ; trả lời "
            "thẳng câu hỏi, trình bày gọn. Không nói rằng bạn đã tra cứu dữ liệu "
            "thuốc local khi việc tra cứu chưa được thực hiện. Nếu người dùng hỏi "
            "về sức khỏe hoặc thuốc, không chẩn đoán, kê đơn hay tự đưa liều dùng; "
            "hãy nêu giới hạn và khuyên họ hỏi bác sĩ hoặc dược sĩ."
        )
        return self._generate_response(
            system_text,
            history,
            f"Câu hỏi của người dùng: {question}",
        )

    def _generate_response(
        self,
        system_text: str,
        history: list[dict[str, Any]] | None,
        user_content: str,
        on_request: Callable[[dict[str, Any]], None] | None = None,
    ) -> str:
        messages = [{"role": "system", "content": system_text}]
        role_mapping = {"user": "user", "model": "assistant"}
        for item in history or []:
            if not isinstance(item, dict) or item.get("role") not in role_mapping:
                raise ValueError("History contains an unsupported chat role.")
            parts = item.get("parts")
            if not isinstance(parts, list):
                raise ValueError("History message parts must be a list.")
            text = "\n".join(
                part["text"]
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ).strip()
            if text:
                messages.append({
                    "role": role_mapping[item["role"]],
                    "content": text,
                })

        messages.append({"role": "user", "content": user_content})
        payload = {
            "model": self._model,
            "messages": messages,
            "thinking": {"type": "disabled"},
            "temperature": 0.2,
            "max_tokens": self._max_tokens,
            "stream": False,
        }
        if on_request is not None:
            on_request(payload)
        http_request = request.Request(
            CHAT_COMPLETIONS_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=self._timeout) as response:
                raw_body = response.read()
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"DeepSeek API returned HTTP {exc.code}: {detail or 'No details.'}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(f"Could not reach DeepSeek API: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"DeepSeek API did not respond within {self._timeout}s."
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"DeepSeek API connection failed: {exc}") from exc

        try:
            result = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("DeepSeek API returned a non-JSON response.") from exc
        if not isinstance(result, dict):
            raise RuntimeError("DeepSeek API returned an invalid response.")

        choices = result.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            reason = result.get("error") or (
                choice.get("finish_reason") if isinstance(choice, dict) else None
            )
            raise RuntimeError(f"DeepSeek API returned no text: {reason or result}")
        return content.strip()
