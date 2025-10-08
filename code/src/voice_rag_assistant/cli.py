from __future__ import annotations

import os
import glob
import json
from typing import List
import click
from rich.console import Console

from .config import settings
from .ingestion import ingest_paths
from .lang_detect import LanguageDetector
from .chunking import chunk_text
from .embeddings import EmbeddingsModel
from .vectorstores import QdrantStore
from .stt import SpeechToText
from .translation import MarianTranslator
from .generation import TextGenerator
from .tts import TextToSpeech

console = Console()


@click.group()
def cli():
    """Multi-Language Voice RAG Assistant CLI"""
    pass


@cli.command()
@click.option("--input", "input_path", required=True, help="File or directory with PDFs/DOCX/TXT")
@click.option("--store", "store_dir", required=True, help="Directory to store Qdrant index")
def index(input_path: str, store_dir: str):
    """Index documents from a path into a Qdrant store."""
    try:
        paths: List[str] = []
        if os.path.isdir(input_path):
            for ext in ("*.pdf", "*.docx", "*.txt"):
                paths.extend(glob.glob(os.path.join(input_path, ext)))
        elif os.path.isfile(input_path):
            paths = [input_path]
        else:
            raise click.ClickException("Input path not found")

        if not paths:
            raise click.ClickException("No supported files found")

        console.log(f"Found {len(paths)} files to ingest")
        docs = ingest_paths(paths)
        ld = LanguageDetector()
        model = EmbeddingsModel(settings.embeddings_model)
        chunks: List[str] = []
        metas: List[dict] = []
        for d in docs:
            lang = ld.detect(d.text)
            parts = chunk_text(d.text, settings.chunk_size, settings.chunk_overlap)
            print("printing parts-----",parts)
            for i, p in enumerate(parts):
                chunks.append(p)
                metas.append({
                    "source": d.metadata.get("source") if d.metadata else d.source_path,
                    "lang": lang,
                    "chunk": i,
                    "text": p  # Save actual chunk text
                })

        if not chunks:
            raise click.ClickException("No text extracted from documents")

        print("printing chunks-----",chunks)
        console.log(f"Creating embeddings for {len(chunks)} chunks...")
        embs = model.embed_documents(chunks)
        store = QdrantStore(dim=len(embs[0]), index_dir=store_dir, collection_name=settings.qdrant_collection_name)
        store.add(embeddings=embs, texts=chunks, metadatas=metas)
        store.save()
        console.log(f"Index saved to {store_dir}")
    except Exception as e:
        raise click.ClickException(str(e))


@cli.command()
@click.option("--store", "store_dir", required=True, help="Directory with Qdrant index")
@click.option("--n", "num", default=5, show_default=True, help="How many sample entries to show")
def inspect(store_dir: str, num: int):
    """Inspect index statistics and sample metadata/texts."""
    try:
        if not os.path.exists(os.path.join(store_dir, "collection_info.json")):
            raise click.ClickException("Index not found. Run 'index' first.")

        store = QdrantStore.load(store_dir)
        total_vecs = len(store.texts)
        console.print(f"[bold]Vectors:[/bold] {total_vecs}")

        console.print("\n[bold]Sample metadata:[/bold]")
        for i in range(min(num, total_vecs)):
            meta = store.metadatas[i] if i < len(store.metadatas) else {}
            console.print(json.dumps(meta, ensure_ascii=False))

        console.print("\n[bold]Sample texts:[/bold]")
        for i in range(min(num, total_vecs)):
            console.print(f"[{i}] " + (store.texts[i][:200] + ("..." if len(store.texts[i]) > 200 else "")))
    except Exception as e:
        raise click.ClickException(str(e))


def build_context_from_results(results):
    """Concatenate actual chunk texts from search results into a single context string."""
    texts = []
    for _, meta, _ in results:
        if isinstance(meta, dict) and "text" in meta:
            texts.append(meta["text"])
        else:
            texts.append(str(meta))
    return "\n\n".join(texts)


@cli.command()
@click.option("--store", "store_dir", required=True, help="Directory with Qdrant index")
@click.option("--audio", "audio_path", required=False, help="Path to wav/mp3 query audio")
@click.option("--text", "text_query", required=False, help="Text query")
@click.option("--k", "top_k", default=4, show_default=True, help="Top-k chunks to retrieve")
def ask(store_dir: str, audio_path: str | None, text_query: str | None, top_k: int):
    """Ask a question using voice or text and run the RAG pipeline."""
    if not os.path.exists(os.path.join(store_dir, "collection_info.json")):
        raise click.ClickException("Index not found. Run 'index' first.")

    # Get query
    query_text = text_query
    print("printing query_text-----",query_text)
    if audio_path and not query_text:
        console.log("Transcribing audio query...")
        asr = SpeechToText(settings.asr_implementation, settings.asr_model)
        query_text = asr.transcribe(audio_path)
        console.log(f"Transcript: {query_text}")

    if not query_text:
        raise click.ClickException("Provide --audio or --text")

    # Detect language
    ld = LanguageDetector()
    print("printing ld-----",ld)
    q_lang = ld.detect(query_text)
    print("printing q_lang-----",q_lang)
    console.log(f"Detected query language: {q_lang}")

    if settings.translate_queries and q_lang != settings.query_target_lang:
        console.log(f"Translating query {q_lang} -> {settings.query_target_lang}")
        translator = MarianTranslator(q_lang, settings.query_target_lang)
        query_for_retrieval = translator.translate(query_text)
    else:
        query_for_retrieval = query_text
    print("printing query_for_retrieval-----",query_for_retrieval)

    # Load store and embeddings
    store = QdrantStore.load(store_dir)
    print("printing store-----",store)
    emb_model = EmbeddingsModel(settings.embeddings_model)
    print("printing emb_model-----",emb_model)
    q_emb = emb_model.embed_query(query_for_retrieval)
    # print("printing q_emb-----",q_emb)
    results = store.search(q_emb, k=top_k)
    # print("printing results-----",results)
    console.log(f"Retrieved {len(results)} chunks")

    # Filter top chunks
    filtered_results = [r for r in results]
    # print("printing filtered_results-----",filtered_results)
    context = build_context_from_results(filtered_results)
    # print("printing context-----",context)

    # Generate answer using strict context
    gen = TextGenerator(
        model_id=settings.hf_model_id,
        device=settings.hf_device,
        max_new_tokens=settings.max_tokens,
        temperature=0.0,
        top_p=1.0,
        do_sample=False
    )
    # print("printing gen-----",gen)
    answer = gen.generate(query_for_retrieval, context, q_lang)
    # print("printing answer-----",answer)
    answer = answer.strip()

    # Optional translation back to query language
    out_text = answer
    # print("printing out_text-----",out_text)
    try:
        if getattr(settings, "auto_answer_in_query_lang", True):
            ans_lang = ld.detect(answer)
            if ans_lang != q_lang:
                answer_words = answer.split()
                MAX_TRANSLATE_TOKENS = 512
                if len(answer_words) > MAX_TRANSLATE_TOKENS:
                    console.log(f"Truncating answer from {len(answer_words)} to {MAX_TRANSLATE_TOKENS} words for translation")
                    answer = " ".join(answer_words[:MAX_TRANSLATE_TOKENS])
                console.log(f"Translating answer {settings.query_target_lang} -> {q_lang}")
                translator = MarianTranslator(settings.query_target_lang, q_lang)
                out_text = translator.translate(answer)
    except Exception as e:
        console.log(f"Answer translation failed: {e}")

    console.print("\n[bold green]Answer:[/bold green] " + out_text)

    # TTS
    try:
        tts = TextToSpeech(settings.tts_implementation, settings.tts_voice, settings.tts_output_dir)
        outfile = tts.synthesize(out_text)
        # print("printing outfile-----",outfile)
        if outfile:
            console.log(f"Saved TTS audio to {outfile}")
    except Exception as e:
        console.log(f"TTS failed: {e}")

    # Show retrieved metadata
    meta = [{"score": s, "meta": m} for (_, m, s) in results]
    # print("printing meta-----",meta)  
    # Use ASCII-safe JSON to avoid Windows console encoding issues
    console.print("\n[bold]Retrieved chunks metadata:[/bold]\n" + json.dumps(meta, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    cli()
