from __future__ import annotations

from typing import Optional


class SpeechToText:
	def __init__(self, implementation: str = "faster_whisper", model_name: str = "medium"):
		self.impl = implementation
		self.model_name = model_name
		self.model = None
		if self.impl == "faster_whisper":
			from faster_whisper import WhisperModel  # type: ignore
			self.model = WhisperModel(self.model_name)
		elif self.impl == "whisper":
			import whisper  # type: ignore
			self.model = whisper.load_model(self.model_name)
		elif self.impl == "vosk":
			import vosk  # type: ignore
			self.model = vosk
		else:
			raise ValueError(f"Unknown ASR implementation: {self.impl}")

	def transcribe(self, audio_path: str) -> str:
		if self.impl == "faster_whisper":
			segments, _ = self.model.transcribe(audio_path)
			return " ".join(segment.text for segment in segments)
		elif self.impl == "whisper":
			result = self.model.transcribe(audio_path)
			return result.get("text", "")
		elif self.impl == "vosk":
			# Expect pre-downloaded Vosk model in environment variable VOSK_MODEL_PATH
			import json
			import wave
			import vosk  # type: ignore
			import os
			model_path = os.getenv("VOSK_MODEL_PATH")
			if not model_path:
				raise RuntimeError("Set VOSK_MODEL_PATH to a local model directory")
			model = vosk.Model(model_path)
			wf = wave.open(audio_path, "rb")
			rec = vosk.KaldiRecognizer(model, wf.getframerate())
			text_parts = []
			while True:
				data = wf.readframes(4000)
				if len(data) == 0:
					break
				if rec.AcceptWaveform(data):
					res = json.loads(rec.Result())
					text_parts.append(res.get("text", ""))
			res = json.loads(rec.FinalResult())
			text_parts.append(res.get("text", ""))
			return " ".join([p for p in text_parts if p])
		else:
			return ""
