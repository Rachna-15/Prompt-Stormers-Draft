from __future__ import annotations

from typing import Optional

try:
	import google.generativeai as genai  # type: ignore
except Exception:  # pragma: no cover
	genai = None  # type: ignore


class SpeechToText:
	def __init__(self, implementation: str = "faster_whisper", model_name: str = "medium"):
		self.impl = implementation
		self.model_name = model_name
		self.model = None
		if self.impl == "faster_whisper":
			from faster_whisper import WhisperModel  # type: ignore
			# Force CPU to avoid missing cuDNN/CUDA DLL issues on Windows
			self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
		elif self.impl == "whisper":
			import whisper  # type: ignore
			# Force CPU to avoid missing cuDNN/CUDA DLL issues on Windows
			self.model = whisper.load_model(self.model_name, device="cpu")
		elif self.impl == "gemini":
			# Configure Gemini client lazily; model is the model id string
			from .config import settings
			if genai is None:
				raise RuntimeError("google-generativeai package not installed. pip install google-generativeai")
			if not settings.gemini_api_key:
				raise RuntimeError("GEMINI_API_KEY not set in environment")
			genai.configure(api_key=settings.gemini_api_key)
			self.model = settings.gemini_model
		elif self.impl == "vosk":
			import vosk  # type: ignore
			self.model = vosk
		else:
			raise ValueError(f"Unknown ASR implementation: {self.impl}")

	def transcribe(self, audio_path: str) -> str:
		if self.impl == "faster_whisper":
			from .config import settings
			try:
				segments, _ = self.model.transcribe(
					audio_path,
					language=settings.asr_language_hint if settings.asr_language_hint else None,
					vad_filter=True,
					beam_size=5,
					task="transcribe",
				)
			except ValueError:
				segments = []
			# Join primary attempt
			text = " ".join(segment.text for segment in segments)
			# If empty, retry with conservative fallback
			if not text.strip():
				try:
					print(f"[DEBUG] Transcribing {audio_path} using language hint: {settings.asr_language_hint}")
					segments, _ = self.model.transcribe(
						audio_path,
						language=None if settings.asr_language_hint == "auto" else settings.asr_language_hint,
						vad_filter=False,
						beam_size=5,
						task="transcribe",
					)
					text = " ".join(segment.text for segment in segments)
				except Exception:
					pass
			return text
		elif self.impl == "whisper":
			result = self.model.transcribe(audio_path)
			return result.get("text", "")
		elif self.impl == "gemini":
			# Call Gemini with strict JSON instruction, return only the transcription string
			from .config import settings
			if genai is None:
				raise RuntimeError("google-generativeai package not installed")
			client = genai.GenerativeModel(self.model)
			with open(audio_path, "rb") as audio_file:
				audio_bytes = audio_file.read()
			prompt_prefix = (
				"You are an expert transcription assistant. "
				"Transcribe the following long audio file accurately, including punctuation, "
				"speaker labels if possible, and ignoring background noise.\n"
				"Your output MUST strictly follow this JSON format (no extra text, only JSON):\n"
				"{\n"
				"  \"transcription\": \"<full transcription text here>\",\n"
				"  \"segments\": [\n"
				"    {\n"
				"      \"speaker\": \"Speaker 1\",\n"
				"      \"start_time\": \"00:00:01.200\",\n"
				"      \"end_time\": \"00:00:05.430\",\n"
				"      \"text\": \"<spoken text>\"\n"
				"    },\n"
				"    {\n"
				"      \"speaker\": \"Speaker 2\",\n"
				"      \"start_time\": \"00:00:06.000\",\n"
				"      \"end_time\": \"00:00:10.800\",\n"
				"      \"text\": \"<spoken text>\"\n"
				"    }\n"
				"  ]\n"
				"}\n"
			)
			# Use Gemini's bytes input via parts
			from google.ai.generativelanguage_v1beta.types import content as types  # type: ignore
			parts = [
				prompt_prefix,
				types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
			]
			response = client.generate_content(parts)
			text = getattr(response, "text", "") or ""
			try:
				import json
				obj = json.loads(text)
				return obj.get("transcription", text)
			except Exception:
				return text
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
