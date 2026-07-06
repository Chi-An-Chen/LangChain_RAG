import re

from rag_config import (
    DEFAULT_LLM_PROVIDER,
    GEMINI_CHAT_MODEL,
    HUGGINGFACE_CHAT_MODEL,
    HUGGINGFACE_MAX_NEW_TOKENS,
    OPENAI_CHAT_MODEL,
    normalize_llm_provider,
    require_google_api_key,
    require_openai_api_key,
)


def get_llm_model(provider: str = DEFAULT_LLM_PROVIDER, temperature: float | None = None):
    normalized_provider = normalize_llm_provider(provider)

    if normalized_provider == "openai":
        require_openai_api_key()
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=OPENAI_CHAT_MODEL,
            temperature=None if temperature is None else temperature,
            reasoning_effort="none",
            max_retries=2,
        )

    if normalized_provider == "gemini":
        require_google_api_key()
        from langchain_google_genai import ChatGoogleGenerativeAI

        gemini_temperature = 1.0 if temperature is None else temperature
        return ChatGoogleGenerativeAI(
            model=GEMINI_CHAT_MODEL,
            temperature=gemini_temperature,
            max_retries=2,
        )

    if normalized_provider == "huggingface":
        return LocalHuggingFaceLLM(temperature=temperature)

    raise ValueError(f"Unsupported LLM provider: {provider}")


class LocalHuggingFaceLLM:
    def __init__(
        self,
        model_id: str = HUGGINGFACE_CHAT_MODEL,
        max_new_tokens: int = HUGGINGFACE_MAX_NEW_TOKENS,
        temperature: float | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            dtype="auto",
        )
        self.tokenizer.clean_up_tokenization_spaces = False

    def invoke(self, prompt) -> str:
        chat_prompt = self._format_prompt(prompt)
        inputs = self.tokenizer(chat_prompt, return_tensors="pt").to(self.model.device)
        generation_kwargs = self._generation_kwargs()
        output_ids = self.model.generate(**inputs, **generation_kwargs)
        prompt_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][prompt_length:]
        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return self._clean_local_output(text)

    def stream(self, prompt):
        yield self.invoke(prompt)

    def _format_prompt(self, prompt) -> str:
        prompt_text = self._prompt_to_text(prompt)
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        return prompt_text

    @staticmethod
    def _prompt_to_text(prompt) -> str:
        if hasattr(prompt, "to_string"):
            return prompt.to_string()
        if hasattr(prompt, "text"):
            return prompt.text
        return str(prompt)

    def _generation_kwargs(self) -> dict:
        if self.temperature is None:
            return {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": False,
                "pad_token_id": self.tokenizer.eos_token_id,
            }

        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": True,
            "temperature": self.temperature,
            "top_p": 0.9,
            "pad_token_id": self.tokenizer.eos_token_id,
        }

    @staticmethod
    def _clean_local_output(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if "</think>" in text:
            text = text.split("</think>")[-1]
        if "<think>" in text:
            text = text.split("<think>")[0]
        text = re.sub(r"<\\|[^>]+\\|>", "", text)

        stop_markers = ("\n問題:", "\n問題：", "\nQuestion:", "\nuser\n", "\nassistant\n")
        for marker in stop_markers:
            if marker in text:
                text = text.split(marker)[0]

        lines = [line.strip() for line in text.strip().splitlines()]
        cleaned_lines = []
        for line in lines:
            if not line or line.lower() in {"assistant", "user"}:
                continue
            if cleaned_lines and line == cleaned_lines[-1]:
                continue
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()
