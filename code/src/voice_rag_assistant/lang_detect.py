from __future__ import annotations

from typing import Optional

try:
	from langdetect import detect  # type: ignore
except Exception:  # pragma: no cover
	detect = None  # type: ignore

try:
	import fasttext  # type: ignore
except Exception:  # pragma: no cover
	fasttext = None  # type: ignore


class LanguageDetector:
	def __init__(self, use_fasttext: bool = False, fasttext_model_path: Optional[str] = None):
		self.use_fasttext = use_fasttext and fasttext is not None
		self.ft_model = None
		if self.use_fasttext and fasttext_model_path:
			self.ft_model = fasttext.load_model(fasttext_model_path)

	def detect(self, text: str) -> str:
		text = (text or "").strip()
		if not text:
			return "unknown"
		if self.use_fasttext and self.ft_model is not None:
			label, _ = self.ft_model.predict(text.replace("\n", " ")[:1000])
			return label[0].replace("__label__", "")
		if detect is None:
			return "unknown"
		try:
			return detect(text)
		except Exception:
			return "unknown"
