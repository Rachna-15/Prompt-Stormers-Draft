from __future__ import annotations

from typing import Optional
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore


def _model_id(src: str, tgt: str) -> str:
	# Helsinki-NLP opus-mt uses language codes like en, es, fr, de, etc.
	return f"Helsinki-NLP/opus-mt-{src}-{tgt}"


class MarianTranslator:
	def __init__(self, src_lang: str, tgt_lang: str):
		self.src = src_lang
		self.tgt = tgt_lang
		mid = _model_id(src_lang, tgt_lang)
		self.tokenizer = AutoTokenizer.from_pretrained(mid)
		self.model = AutoModelForSeq2SeqLM.from_pretrained(mid)

	def translate(self, text: str, max_new_tokens: int = 256) -> str:
		if not text:
			return text
		inputs = self.tokenizer([text], return_tensors="pt", padding=True)
		outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
		return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
