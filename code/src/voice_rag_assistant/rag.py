from __future__ import annotations

from typing import List, Tuple


def build_context(results: List[Tuple[str, dict, float]], max_chars: int = 2000) -> str:
	parts: List[str] = []
	acc = 0
	for text, meta, score in results:
		chunk = text.strip()
		if not chunk:
			continue
		if acc + len(chunk) > max_chars:
			remain = max(0, max_chars - acc)
			parts.append(chunk[:remain])
			break
		parts.append(chunk)
		acc += len(chunk)
	return "\n\n".join(parts)
