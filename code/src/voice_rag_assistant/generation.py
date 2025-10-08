from __future__ import annotations

from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore
import os
from typing import Optional

try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore

try:
    # Lazy import to avoid cycles in non-OpenAI paths
    from .config import settings  # type: ignore
except Exception:
    settings = None  # type: ignore

try:
    # Optional import for fallback language detection in generator
    from .lang_detect import LanguageDetector  # type: ignore
except Exception:
    LanguageDetector = None  # type: ignore

def build_prompt(query: str, context: str, lang: str = "en") -> str:
	
    """
    Build a grounded prompt for the generator.
    """
    return f"""
You are an assistant that answers questions using ONLY the provided context.

Instructions:
1. Detect the language of the user query.
2. Translate the query into the document’s language for searching the context.
3. Answer the question using ONLY the provided context. 
   - If the answer is not in the context, say: "I could not find this information in the documents."
4. Translate the final answer back into the same language as the user query before responding.

Question ({lang}): {query}

Context:
{context}

Answer ({lang}):
""".strip()

class TextGenerator:
    def __init__(self, model_id: str, device: str = "cpu", max_new_tokens: int = 256, temperature: float = 0.2, top_p: float = 0.9, do_sample:bool = True):
        self.model_id = model_id
        self.device = 0 if device == "cuda" else -1
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample

        # Decide OpenAI-compatible path for models served via OpenAI API (gpt, OpenRouter, z-ai, etc.)
        openai_like_id = (":" in (self.model_id or "")) or ("/" in (self.model_id or ""))
        env_base_url = os.getenv("OPENAI_BASE_URL")
        settings_base_url = getattr(settings, "openai_base_url", None) if settings is not None else None
        self.use_openai = ("gpt" in (self.model_id or "").lower()) or bool(openai_like_id or env_base_url or settings_base_url)

        if self.use_openai:
            if OpenAI is None:
                raise ImportError("openai package not installed. Add 'openai' to requirements and set OPENAI_API_KEY.")
            # Resolve API key from env or settings (support both OPENAI_API_KEY and Z_AI_KEY)
            api_key = os.getenv("OPENAI_API_KEY") or os.getenv("Z_AI_KEY")
            if not api_key and settings is not None:
                api_key = getattr(settings, "openai_api_key", None)
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY not set. Set the environment variable OPENAI_API_KEY or provide settings.openai_api_key."
                )
            # Optional custom base URL (e.g., OpenRouter, vendor gateways)
            base_url = env_base_url or settings_base_url
            if base_url:
                self.client = OpenAI(api_key=api_key, base_url=base_url)
            else:
                self.client = OpenAI(api_key=api_key)
            self.generator = None
        else:
            self.client = None
            self.generator = pipeline(
                task="text-generation",
                model=self.model_id,
                tokenizer=self.model_id,
                device=self.device,
            )

    def generate(self, query: str, context: str, lang: str = "en") -> str:
        # Debug prints removed to avoid Unicode issues on Windows consoles
        # Fallback: auto-detect language if not provided
        if not lang and LanguageDetector is not None:
            try:
                detector = LanguageDetector()
                lang = detector.detect(query)
            except Exception:
                lang = "en"

        # Detect context language (heuristic) to inform model about mismatch
        context_lang = None
        if LanguageDetector is not None:
            try:
                detector2 = LanguageDetector()
                context_lang = detector2.detect(context[:400])
            except Exception:
                context_lang = None

        prompt = build_prompt(query, context, lang)
        # Debug prints removed to avoid Unicode issues on Windows consoles

        if self.use_openai:
            # Use Chat Completions API (strict RAG, explicit context and language)
            # Debug prints removed to avoid Unicode issues on Windows consoles
            system_rules = (
                f"You are a strict RAG assistant. Use ONLY the information provided in the {context} "
                "Cite from the context when possible. If the answer is not present, reply exactly: \"I could not find this information in the documents.\" "
                f"Always answer in the user's language: {lang}. Do not add external knowledge. Be concise."
            )
            context_lang_note = f"Context language: {context_lang}." if context_lang else ""
            user_content = (
                f"Query language: {lang}. {context_lang_note}\n"
                f"Query: {query}\n\n<context>\n{context}\n</context>"
            )

            # Add OpenRouter-specific headers if using OpenRouter
            extra_headers = {}
            base_url_value = getattr(self.client, "base_url", None)
            base_url_str = str(base_url_value) if base_url_value is not None else ""
            if "openrouter.ai" in base_url_str:
                extra_headers = {
                    "HTTP-Referer": "https://github.com/your-repo",  # Optional: for analytics
                    "X-Title": "Voice RAG Assistant",  # Optional: for analytics
                }
            
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=[
                    {"role": "system", "content": system_rules},
                    {"role": "user", "content": user_content},
                ],
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_new_tokens,
                extra_headers=extra_headers,
            )
            text = resp.choices[0].message.content or ""
            return text.strip()
        else:
            # Debug prints removed to avoid Unicode issues on Windows consoles
            outputs: List[dict] = self.generator(
                prompt,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=self.do_sample,
                repetition_penalty=2.0,
                no_repeat_ngram_size=3,
                return_full_text=False,
            )
            text = outputs[0]["generated_text"]
            return text[len(prompt):].strip() if text.startswith(prompt) else text
