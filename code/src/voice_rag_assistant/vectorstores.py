from __future__ import annotations

import os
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


class WeaviateStore:
	def __init__(self, url: str, api_key: Optional[str], index_name: str):
		if weaviate is None:
			raise RuntimeError("weaviate-client not installed")
		auth = weaviate.AuthApiKey(api_key) if api_key else None
		self.client = weaviate.Client(url, auth_client_secret=auth)
		self.index_name = index_name

	# Minimal interface placeholder. Users can extend as needed.
