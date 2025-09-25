from __future__ import annotations

import os
from typing import Optional


class TextToSpeech:
	def __init__(self, implementation: str = "coqui", voice: Optional[str] = None, output_dir: str = "./data/tts"):
		self.impl = implementation
		self.voice = voice
		self.output_dir = output_dir
		os.makedirs(self.output_dir, exist_ok=True)
		self.model = None
		if self.impl == "coqui":
			from TTS.api import TTS  # type: ignore
			self.model = TTS(model_name=self.voice or "tts_models/multilingual/multi-dataset/your_tts")
		elif self.impl == "gtts":
			from gtts import gTTS  # type: ignore
			self.model = gTTS
		else:
			raise ValueError(f"Unknown TTS implementation: {self.impl}")

	def synthesize(self, text: str, out_name: str = "answer.wav") -> str:
		if not text:
			return ""
		path = os.path.join(self.output_dir, out_name)
		if self.impl == "coqui":
			self.model.tts_to_file(text=text, file_path=path)
			return path
		elif self.impl == "gtts":
			# Save directly to MP3 to avoid ffmpeg dependency on Windows
			mp3_path = os.path.join(self.output_dir, "answer.mp3")
			self.model(text).save(mp3_path)
			return mp3_path
		return ""
