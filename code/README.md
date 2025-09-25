## Multi-Language Voice RAG Assistant (Open-Source)

- Ingests PDFs/DOCX/TXT in any language
- Detects language, chunks, embeds with multilingual model
- Vector store: FAISS (local) or Weaviate (optional)
- Voice queries: Whisper or Vosk
- Optional query/answer translation: MarianMT
- Retrieval with LangChain; generation via open-source multilingual LLMs
- TTS: Coqui TTS or gTTS

### Quickstart

1) Create venv and install deps
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1  # Windows PowerShell
pip install -r requirements.txt
```

2) Index documents
```bash
python -m src.voice_rag_assistant.cli index --input ./samples --store ./data/index
```

3) Ask (voice or text)
```bash
python -m src.voice_rag_assistant.cli ask --store ./data/index --audio ./samples/query.wav
# or
python -m src.voice_rag_assistant.cli ask --store ./data/index --text "¿Cuál es el resumen?"
```

See `src/voice_rag_assistant/config.py` for configuration via env vars.
