from __future__ import annotations

import os
import logging
from typing import List, Tuple, Optional
import json

import numpy as np  # type: ignore

try:
	import faiss  # type: ignore
except Exception:
	faiss = None  # type: ignore

try:
	import weaviate  # type: ignore
except Exception:
	weaviate = None  # type: ignore

try:
	from qdrant_client import QdrantClient  # type: ignore
	from qdrant_client.http import models  # type: ignore
	from qdrant_client.http.exceptions import UnexpectedResponse  # type: ignore
except Exception:
	QdrantClient = None  # type: ignore
	models = None  # type: ignore
	UnexpectedResponse = None  # type: ignore

logger = logging.getLogger(__name__)


class VectorDatabaseError(Exception):
	"""Custom exception for vector database errors"""
	pass


class FaissStore:
	def __init__(self, dim: int, index_dir: str):
		self.dim = dim
		self.index_dir = index_dir
		self.ids: List[str] = []
		self.metadatas: List[dict] = []
		self.texts: List[str] = []
		self.index = faiss.IndexFlatIP(dim) if faiss is not None else None

	def add(self, embeddings: List[List[float]], texts: List[str], metadatas: List[dict]):
		if self.index is None:
			raise RuntimeError("faiss not available")
		x = np.array(embeddings, dtype=np.float32)
		self.index.add(x)
		start = len(self.ids)
		for i, (t, m) in enumerate(zip(texts, metadatas)):
			self.ids.append(str(start + i))
			self.texts.append(t)
			self.metadatas.append(m)

	def save(self):
		if self.index is None:
			return
		os.makedirs(self.index_dir, exist_ok=True)
		faiss.write_index(self.index, os.path.join(self.index_dir, "index.faiss"))
		# persist texts and metadata (human-readable, safe)
		with open(os.path.join(self.index_dir, "texts.txt"), "w", encoding="utf-8") as f:
			for t in self.texts:
				f.write(t.replace("\n", " ") + "\n")
		with open(os.path.join(self.index_dir, "meta.jsonl"), "w", encoding="utf-8") as f:
			for m in self.metadatas:
				f.write(json.dumps(m, ensure_ascii=False) + "\n")

	@classmethod
	def load(cls, index_dir: str) -> "FaissStore":
		index = faiss.read_index(os.path.join(index_dir, "index.faiss")) if faiss is not None else None
		store = cls(dim=index.d if index is not None else 384, index_dir=index_dir)
		store.index = index
		# load texts/metas
		texts_path = os.path.join(index_dir, "texts.txt")
		meta_path_jsonl = os.path.join(index_dir, "meta.jsonl")
		meta_path_tsv = os.path.join(index_dir, "meta.tsv")  # backward-compat
		if os.path.exists(texts_path):
			with open(texts_path, "r", encoding="utf-8") as f:
				store.texts = [line.rstrip("\n") for line in f]
		if os.path.exists(meta_path_jsonl):
			with open(meta_path_jsonl, "r", encoding="utf-8") as f:
				store.metadatas = [json.loads(line) for line in f if line.strip()]
		elif os.path.exists(meta_path_tsv):
			# legacy format: python literal per-line; avoid eval, try json first, then literal safely
			import ast
			with open(meta_path_tsv, "r", encoding="utf-8") as f:
				parsed: List[dict] = []
				for line in f:
					line = line.rstrip("\n")
					if not line:
						continue
					try:
						parsed.append(json.loads(line))
					except Exception:
						try:
							parsed.append(ast.literal_eval(line))
						except Exception:
							parsed.append({})
				store.metadatas = parsed
		return store

	def search(self, query_embedding: List[float], k: int) -> List[Tuple[str, dict, float]]:
		if self.index is None:
			raise RuntimeError("faiss not available")
		q = np.array([query_embedding], dtype=np.float32)
		dists, idxs = self.index.search(q, k)
		results: List[Tuple[str, dict, float]] = []
		for idx, dist in zip(idxs[0], dists[0]):
			if idx == -1:
				continue
			text = self.texts[idx] if idx < len(self.texts) else ""
			meta = self.metadatas[idx] if idx < len(self.metadatas) else {}
			results.append((text, meta, float(dist)))
		return results


class QdrantStore:
	def __init__(self, dim: int, index_dir: str, collection_name: str = "documents"):
		if QdrantClient is None:
			raise RuntimeError("qdrant-client not available")
		self.dim = dim
		self.index_dir = index_dir
		self.collection_name = collection_name
		self.ids: List[str] = []
		self.metadatas: List[dict] = []
		self.texts: List[str] = []
		self.embeddings: List[List[float]] = []
		
		# Initialize client connection
		self._initialize_client()
		
		# Create collection if it doesn't exist
		try:
			self.client.get_collection(collection_name)
		except (UnexpectedResponse, ValueError):
			self.client.create_collection(
				collection_name=collection_name,
				vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
			)

	def _initialize_client(self):
		"""Initialize Qdrant client"""
		try:
			# Import settings here to avoid circular imports
			from .config import settings
			
			client_kwargs = {
				"host": settings.qdrant_host,
				"port": settings.qdrant_port,
			}
			
			# Add API key if provided
			if settings.qdrant_api_key:
				client_kwargs["api_key"] = settings.qdrant_api_key
			
			self.client = QdrantClient(**client_kwargs)
			
			# Test connection
			collections = self.client.get_collections()
			logger.info(
				f"Connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}"
			)
			
		except Exception as e:
			logger.error(f"Failed to connect to Qdrant: {e}")
			raise VectorDatabaseError(f"Qdrant connection failed: {e}")

	def add(self, embeddings: List[List[float]], texts: List[str], metadatas: List[dict]):
		if self.client is None:
			raise RuntimeError("qdrant-client not available")
		
		start = len(self.ids)
		points = []
		
		for i, (emb, text, meta) in enumerate(zip(embeddings, texts, metadatas)):
			point_id = start + i
			self.ids.append(str(point_id))
			self.texts.append(text)
			self.metadatas.append(meta)
			self.embeddings.append(emb)
			
			points.append(models.PointStruct(
				id=point_id,
				vector=emb,
				payload={"text": text, "metadata": meta}
			))
		
		if points:
			self.client.upsert(
				collection_name=self.collection_name,
				points=points
			)

	def save(self):
		if self.client is None:
			return
		
		os.makedirs(self.index_dir, exist_ok=True)
		
		# Save collection data to disk
		collection_info = self.client.get_collection(self.collection_name)
		
		# Save texts and metadata (same format as FAISS for compatibility)
		with open(os.path.join(self.index_dir, "texts.txt"), "w", encoding="utf-8") as f:
			for t in self.texts:
				f.write(t.replace("\n", " ") + "\n")
		
		with open(os.path.join(self.index_dir, "meta.jsonl"), "w", encoding="utf-8") as f:
			for m in self.metadatas:
				f.write(json.dumps(m, ensure_ascii=False) + "\n")
		
		# Save embeddings for reloading
		with open(os.path.join(self.index_dir, "embeddings.npy"), "wb") as f:
			np.save(f, np.array(self.embeddings))
		
		# Save collection info
		with open(os.path.join(self.index_dir, "collection_info.json"), "w", encoding="utf-8") as f:
			json.dump({
				"collection_name": self.collection_name,
				"vectors_count": collection_info.vectors_count,
				"dimension": self.dim
			}, f, ensure_ascii=False)

	@classmethod
	def load(cls, index_dir: str) -> "QdrantStore":
		if QdrantClient is None:
			raise RuntimeError("qdrant-client not available")
		
		# Load collection info
		info_path = os.path.join(index_dir, "collection_info.json")
		if not os.path.exists(info_path):
			raise RuntimeError(f"Collection info not found at {info_path}")
		
		with open(info_path, "r", encoding="utf-8") as f:
			info = json.load(f)
		
		store = cls(dim=info["dimension"], index_dir=index_dir, collection_name=info["collection_name"])
		
		# Load texts and metadata
		texts_path = os.path.join(index_dir, "texts.txt")
		meta_path_jsonl = os.path.join(index_dir, "meta.jsonl")
		embeddings_path = os.path.join(index_dir, "embeddings.npy")
		
		if os.path.exists(texts_path):
			with open(texts_path, "r", encoding="utf-8") as f:
				store.texts = [line.rstrip("\n") for line in f]
		
		if os.path.exists(meta_path_jsonl):
			with open(meta_path_jsonl, "r", encoding="utf-8") as f:
				store.metadatas = [json.loads(line) for line in f if line.strip()]
		
		if os.path.exists(embeddings_path):
			embeddings_array = np.load(embeddings_path)
			store.embeddings = embeddings_array.tolist()
		
		# Recreate collection with existing data
		try:
			store.client.delete_collection(store.collection_name)
		except UnexpectedResponse:
			pass
		
		store.client.create_collection(
			collection_name=store.collection_name,
			vectors_config=models.VectorParams(size=store.dim, distance=models.Distance.COSINE)
		)
		
		# Re-add all points with actual embeddings
		if store.texts and store.metadatas and store.embeddings:
			points = []
			for i, (text, meta, emb) in enumerate(zip(store.texts, store.metadatas, store.embeddings)):
				points.append(models.PointStruct(
					id=i,
					vector=emb,
					payload={"text": text, "metadata": meta}
				))
			
			if points:
				store.client.upsert(
					collection_name=store.collection_name,
					points=points
				)
		
		return store

	def search(self, query_embedding: List[float], k: int) -> List[Tuple[str, dict, float]]:
		if self.client is None:
			raise RuntimeError("qdrant-client not available")
		
		search_results = self.client.query_points(
			collection_name=self.collection_name,
			query=query_embedding,
			limit=k
		).points
		
		results: List[Tuple[str, dict, float]] = []
		for result in search_results:
			text = result.payload.get("text", "")
			meta = result.payload.get("metadata", {})
			score = float(result.score)
			results.append((text, meta, score))
		
		return results


class WeaviateStore:
	def __init__(self, url: str, api_key: Optional[str], index_name: str):
		if weaviate is None:
			raise RuntimeError("weaviate-client not installed")
		auth = weaviate.AuthApiKey(api_key) if api_key else None
		self.client = weaviate.Client(url, auth_client_secret=auth)
		self.index_name = index_name

	# Minimal interface placeholder. Users can extend as needed.
