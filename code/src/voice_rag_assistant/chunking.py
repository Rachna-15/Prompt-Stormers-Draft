from __future__ import annotations

from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
	text = text or ""
	if not text.strip():
		return []
	splitter = RecursiveCharacterTextSplitter(
		chunk_size=chunk_size,
		chunk_overlap=chunk_overlap,
		add_start_index=True,
	)
	chunks = splitter.split_text(text)
	return chunks
