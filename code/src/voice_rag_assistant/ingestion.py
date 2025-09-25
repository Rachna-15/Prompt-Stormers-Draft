from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, List, Optional

import pdfplumber  # type: ignore
from docx import Document  # type: ignore
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from typing import Tuple
import hashlib
from .vectorstores import FaissStore


@dataclass
class IngestedDocument:
    text: str
    source_path: str
    metadata: Optional[dict] = None


# --------------------------
# File readers
# --------------------------
def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_pdf(path: str) -> str:
    texts: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                continue
    return "\n".join(texts).strip()


def read_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


# --------------------------
# Ingestion logic
# --------------------------
def ingest_paths(paths: Iterable[str]) -> List[IngestedDocument]:
    collected: List[IngestedDocument] = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        lower = path.lower()
        try:
            if lower.endswith(".pdf"):
                text = read_pdf(path)
            elif lower.endswith(".docx"):
                text = read_docx(path)
            elif lower.endswith(".txt") or lower.endswith(".text"):
                text = read_txt(path)
            else:
                continue
        except Exception as e:
            print(f"⚠️ Failed to read {path}: {e}")
            continue

        if text and text.strip():
            collected.append(
                IngestedDocument(
                    text=text.strip(),
                    source_path=path,
                    metadata={"source": os.path.basename(path)},
                )
            )
    return collected


# --------------------------
# Save embeddings to FAISS
# --------------------------
def _hash_text(text: str) -> str:
    h = hashlib.sha256()
    h.update(text.encode("utf-8", errors="ignore"))
    return h.hexdigest()


def save_embeddings(documents: List[IngestedDocument], index_dir="./data/index"):
    if not os.path.exists(index_dir):
        os.makedirs(index_dir)

    # Load multilingual embedding model
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    texts = [doc.text for doc in documents]
    if not texts:
        print("No texts to embed")
        return

    embeddings = model.encode(texts, convert_to_numpy=False, normalize_embeddings=True).tolist()
    dim = len(embeddings[0])

    store = FaissStore(dim=dim, index_dir=index_dir)
    metas = []
    for d in documents:
        meta = d.metadata or {"source": os.path.basename(d.source_path)}
        meta["hash"] = _hash_text(d.text)
        metas.append(meta)
    store.add(embeddings=embeddings, texts=texts, metadatas=metas)
    store.save()
    print(f"✅ Stored {len(documents)} embeddings in {index_dir}")


# --------------------------
# Main CLI
# --------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_path", type=str, required=True)
    args = parser.parse_args()

    docs_path = args.docs_path
    print(f"📂 Scanning folder: {docs_path}")

    # Collect all file paths
    file_paths = []
    for root, _, files in os.walk(docs_path):
        for file in files:
            file_paths.append(os.path.join(root, file))

    print(f"🔎 Found {len(file_paths)} files")

    ingested = ingest_paths(file_paths)

    print(f"✅ Successfully ingested {len(ingested)} documents")
    for doc in ingested:
        print(f"   - {doc.source_path} ({len(doc.text)} chars)")

    # Create embeddings if any documents ingested
    if ingested:
        save_embeddings(ingested)
