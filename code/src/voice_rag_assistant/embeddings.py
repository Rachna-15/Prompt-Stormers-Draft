from __future__ import annotations

from typing import List
from sentence_transformers import SentenceTransformer  # type: ignore


class EmbeddingsModel:
	def __init__(self, model_name: str):
		self.model = SentenceTransformer(model_name)

	def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Use numpy output then convert to lists for downstream vector store add
		return self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).tolist()

	def embed_query(self, text: str) -> List[float]:
		return self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0].tolist()
