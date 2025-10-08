from __future__ import annotations
from typing import List, Tuple

def build_context(results: List[Tuple[str, dict, float]], max_chars: int = 2000, top_k: int = 4) -> str:
    """
    Build context string from retrieved results.

    Args:
        results (List[Tuple[str, dict, float]]): Retrieved (text, metadata, score).
        max_chars (int): Maximum total characters in context.
        top_k (int): Number of top results to include.

    Returns:
        str: Concatenated context.
    """
    parts: List[str] = []
    acc = 0

    for i, (text, meta, score) in enumerate(results[:top_k]):   # 👈 added enumerate
        chunk = text.strip()
        if not chunk:
            continue

        # Debug log
        print(f"\n--- Retrieved #{i+1} [score={score:.3f}, source={meta.get('source')}, lang={meta.get('lang')}] ---")
        print(chunk[:400] + ("..." if len(chunk) > 400 else ""))

        if acc + len(chunk) > max_chars:
            remain = max(0, max_chars - acc)
            parts.append(chunk[:remain])
            break

        parts.append(chunk)
        acc += len(chunk)

    return "\n\n".join(parts)
