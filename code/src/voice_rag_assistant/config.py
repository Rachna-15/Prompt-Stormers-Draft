from __future__ import annotations

import os
from pydantic import BaseModel
from typing import Optional

try:
	from dotenv import load_dotenv  # type: ignore
	load_dotenv()
except Exception:
	pass


class Settings(BaseModel):
	# Vector store
	vector_store: str = os.getenv("VECTOR_STORE", "qdrant")
	index_dir: str = os.getenv("INDEX_DIR", "./data/index")
	
	# Qdrant configuration
	qdrant_collection_name: str = os.getenv("QDRANT_COLLECTION_NAME", "documents")
	qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
	qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
	qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY")
	weaviate_url: Optional[str] = os.getenv("WEAVIATE_URL")
	weaviate_api_key: Optional[str] = os.getenv("WEAVIATE_API_KEY")
	weaviate_index_name: str = os.getenv("WEAVIATE_INDEX_NAME", "documents")

	# Embeddings
	embeddings_model: str = os.getenv(
		"EMBEDDINGS_MODEL",
		"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
	)

	# Chunking
	chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
	chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

	# ASR
	asr_implementation: str = os.getenv("ASR_IMPLEMENTATION", "faster_whisper")
	asr_model: str = os.getenv("ASR_MODEL", "medium")
	asr_language_hint: Optional[str] = os.getenv("ASR_LANGUAGE_HINT", "auto")

	# Gemini (for ASR when asr_implementation == "gemini")
	gemini_api_key: Optional[str] = os.getenv("GEMINI_API_KEY","AIzaSyCJwEQ50U8Fr-817utVNW3csNeZKcXHCxw")
	gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

	# Translation
	translate_queries: bool = os.getenv("TRANSLATE_QUERIES", "true").lower() == "true"
	translate_answers: bool = os.getenv("TRANSLATE_ANSWERS", "true").lower() == "true"
	auto_answer_in_query_lang: bool = os.getenv("AUTO_ANSWER_IN_QUERY_LANG", "true").lower() == "true"
	query_target_lang: str = os.getenv("QUERY_TARGET_LANG", "fr")
	answer_target_lang: str = os.getenv("ANSWER_TARGET_LANG", "en")

	# Generation
	hf_model_id: str = os.getenv("HF_MODEL_ID", "z-ai/glm-4.5-air:free")
	hf_device: str = os.getenv("HF_DEVICE", "cpu")  # cuda | cpu
	max_tokens: int = int(os.getenv("MAX_TOKENS", "512"))
	temperature: float = float(os.getenv("TEMPERATURE", "0"))
	top_p: float = float(os.getenv("TOP_P", "0.95"))
	# OpenAI
	openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY", "")  # You'll need to get your OpenRouter API key
	openai_base_url: Optional[str] = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")

	# TTS (default to gtts for broader Python compatibility)
	tts_implementation: str = os.getenv("TTS_IMPLEMENTATION", "gtts")
	tts_voice: str = os.getenv(
		"TTS_VOICE", "tts_models/multilingual/multi-dataset/your_tts"
	)
	tts_output_dir: str = os.getenv("TTS_OUTPUT_DIR", "./data/tts")


settings = Settings()
