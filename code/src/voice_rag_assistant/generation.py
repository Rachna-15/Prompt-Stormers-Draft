from __future__ import annotations

from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore


class TextGenerator:
	def __init__(self, model_id: str, device: str = "cpu", max_new_tokens: int = 512, temperature: float = 0.3, top_p: float = 0.95):
		self.model_id = model_id
		self.device = 0 if device == "cuda" else -1
		self.max_new_tokens = max_new_tokens
		self.temperature = temperature
		self.top_p = top_p
		self.generator = pipeline(
			task="text-generation",
			model=self.model_id,
			tokenizer=self.model_id,
			device=self.device,
		)

	def generate(self, prompt: str) -> str:
		outputs: List[dict] = self.generator(
			prompt,
			max_new_tokens=self.max_new_tokens,
			temperature=self.temperature,
			top_p=self.top_p,
		)
		text = outputs[0]["generated_text"]
		return text[len(prompt):].strip() if text.startswith(prompt) else text
