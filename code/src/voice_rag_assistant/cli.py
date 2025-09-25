from __future__ import annotations

import os
import sys
import glob
import json
import click
from typing import List
import json
from rich.console import Console

from .config import settings
from .ingestion import ingest_paths
from .lang_detect import LanguageDetector
from .chunking import chunk_text
from .embeddings import EmbeddingsModel
from .vectorstores import FaissStore
from .stt import SpeechToText
from .translation import MarianTranslator
from .rag import build_context
from .generation import TextGenerator
from .tts import TextToSpeech

console = Console()


@click.group()
def cli():
	"""Multi-Language Voice RAG Assistant CLI"""
	pass


@cli.command()
@click.option("--input", "input_path", required=True, help="File or directory with PDFs/DOCX/TXT")
@click.option("--store", "store_dir", required=True, help="Directory to store FAISS index")
def index(input_path: str, store_dir: str):
	"""Index documents from a path into a FAISS store."""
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
			for i, p in enumerate(parts):
				chunks.append(p)
				metas.append({"source": d.metadata.get("source") if d.metadata else d.source_path, "lang": lang, "chunk": i})

		if not chunks:
			raise click.ClickException("No text extracted from documents")

		console.log(f"Creating embeddings for {len(chunks)} chunks...")
		embs = model.embed_documents(chunks)
		store = FaissStore(dim=len(embs[0]), index_dir=store_dir)
		store.add(embeddings=embs, texts=chunks, metadatas=metas)
		store.save()
		console.log(f"Index saved to {store_dir}")
	except Exception as e:
		raise click.ClickException(str(e))


@cli.command()
@click.option("--store", "store_dir", required=True, help="Directory with FAISS index")
@click.option("--n", "num", default=5, show_default=True, help="How many sample entries to show")
def inspect(store_dir: str, num: int):
	"""Inspect index statistics and sample metadata/texts."""
	try:
		if not os.path.exists(os.path.join(store_dir, "index.faiss")):
			raise click.ClickException("Index not found. Run 'index' first.")
		store = FaissStore.load(store_dir)
		total_vecs = len(store.texts)
		console.print(f"[bold]Vectors:[/bold] {total_vecs}")
		# Show samples
		console.print("\n[bold]Sample metadata:[/bold]")
		for i in range(min(num, total_vecs)):
			meta = store.metadatas[i] if i < len(store.metadatas) else {}
			console.print(json.dumps(meta, ensure_ascii=False))
		console.print("\n[bold]Sample texts:[/bold]")
		for i in range(min(num, total_vecs)):
			console.print(f"[{i}] " + (store.texts[i][:200] + ("..." if len(store.texts[i]) > 200 else "")))
	except Exception as e:
		raise click.ClickException(str(e))


@cli.command()
@click.option("--store", "store_dir", required=True, help="Directory with FAISS index")
@click.option("--audio", "audio_path", required=False, help="Path to wav/mp3 query audio")
@click.option("--text", "text_query", required=False, help="Text query")
@click.option("--k", "top_k", default=4, show_default=True, help="Top-k chunks to retrieve")
def ask(store_dir: str, audio_path: str | None, text_query: str | None, top_k: int):
	"""Ask a question using voice or text and run the RAG pipeline."""
	if not os.path.exists(os.path.join(store_dir, "index.faiss")):
		raise click.ClickException("Index not found. Run 'index' first.")

	query_text = text_query
	if audio_path and not query_text:
		console.log("Transcribing audio query...")
		asr = SpeechToText(settings.asr_implementation, settings.asr_model)
		query_text = asr.transcribe(audio_path)
		console.log(f"Transcript: {query_text}")

	if not query_text:
		raise click.ClickException("Provide --audio or --text")

	# Detect query language and optionally translate to target
	ld = LanguageDetector()
	q_lang = ld.detect(query_text)
	console.log(f"Detected query language: {q_lang}")
	if settings.translate_queries and q_lang != settings.query_target_lang:
		console.log(f"Translating query {q_lang}->{settings.query_target_lang}")
		translator = MarianTranslator(q_lang, settings.query_target_lang)
		query_for_retrieval = translator.translate(query_text)
	else:
		query_for_retrieval = query_text

	# Load store and embeddings
	store = FaissStore.load(store_dir)
	emb_model = EmbeddingsModel(settings.embeddings_model)
	q_emb = emb_model.embed_query(query_for_retrieval)
	results = store.search(q_emb, k=top_k)
	console.log(f"Retrieved {len(results)} chunks")

	context = build_context(results)
	prompt = (
		"You are a helpful multilingual assistant. Use the following context to answer.\n\n"
		f"Context:\n{context}\n\n"
		f"Question: {query_for_retrieval}\n\n"
		f"Please answer in the same language as the question ({q_lang}).\nAnswer:"
	)
	gen = TextGenerator(
		model_id=settings.hf_model_id,
		device=settings.hf_device,
		max_new_tokens=settings.max_tokens,
		temperature=settings.temperature,
		top_p=settings.top_p,
	)
	answer = gen.generate(prompt)

	# Optionally translate answer back
	# Auto-answer in user's language if enabled; skip if it's already in the same language
	out_text = answer
	if getattr(settings, "auto_answer_in_query_lang", True):
		# If the model already answered in q_lang, don't translate
		ld_out = LanguageDetector()
		ans_lang = ld_out.detect(answer)
		if ans_lang != q_lang:
			answer_src_lang = settings.query_target_lang
			answer_tgt_lang = q_lang
			if answer_src_lang != answer_tgt_lang:
				try:
					console.log(f"Translating answer {answer_src_lang}->{answer_tgt_lang}")
					translator = MarianTranslator(answer_src_lang, answer_tgt_lang)
					out_text = translator.translate(answer)
				except Exception as e:
					console.log(f"Answer translation failed: {e}")
	else:
		if settings.translate_answers and settings.answer_target_lang != settings.query_target_lang:
			console.log(f"Translating answer {settings.query_target_lang}->{settings.answer_target_lang}")
			translator = MarianTranslator(settings.query_target_lang, settings.answer_target_lang)
			out_text = translator.translate(answer)

	console.print("\n[bold green]Answer:[/bold green] " + out_text)

	# TTS
	try:
		tts = TextToSpeech(settings.tts_implementation, settings.tts_voice, settings.tts_output_dir)
		outfile = tts.synthesize(out_text)
		if outfile:
			console.log(f"Saved TTS audio to {outfile}")
	except Exception as e:
		console.log(f"TTS failed: {e}")

	# Show retrieved metadata for transparency
	meta = [{"score": s, "meta": m} for (_, m, s) in results]
	console.print("\n[bold]Retrieved chunks metadata:[/bold]\n" + json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
	cli()
