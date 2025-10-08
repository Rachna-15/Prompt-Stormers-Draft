"""
Voice RAG Assistant - Microphone Query Interface

This script allows users to ask questions by speaking into a microphone.
It records audio, transcribes it, and passes the query to the RAG system using QdrantDB.

Key features:
- Records audio from microphone using sounddevice
- Transcribes audio using the CLI's built-in ASR
- Uses QdrantDB for vector storage and retrieval
- Generates responses with TTS output
- Handles temporary file cleanup automatically
"""

import sounddevice as sd
import soundfile as sf
import tempfile
import subprocess
from pathlib import Path

# -------------------
# Configuration
# -------------------
DURATION = 8  # seconds of audio to record
SAMPLE_RATE = 44100
CHANNELS = 1
QDRANT_STORE_DIR = "./data/index"  # path to your Qdrant index
TOP_K = 4

# -------------------
# Function to record audio
# -------------------
def record_audio(duration: int = DURATION, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> str:
    print(f"Recording {duration} seconds of audio from microphone...")
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=channels)
    sd.wait()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        wav_path = tmp_file.name
        sf.write(wav_path, recording, sample_rate)
    print(f"Audio recorded and saved temporarily at: {wav_path}")
    return wav_path

# -------------------
# Function to call CLI 'ask'
# -------------------
def ask_audio_query(wav_path: str, store_dir: str = QDRANT_STORE_DIR, top_k: int = TOP_K):
    """
    Call the CLI ask command with audio input using QdrantDB.
    The CLI will handle transcription, retrieval, and response generation.
    """
    import subprocess
    from pathlib import Path
    
    cmd = [
        "python", "-m", "src.voice_rag_assistant.cli", "ask",
        "--store", store_dir,
        "--audio", wav_path,
        "--k", str(top_k)
    ]
    
    print(f"Running query with QdrantDB store at: {store_dir}")
    print(f"Audio file: {wav_path}")
    print(f"Retrieving top {top_k} chunks")
    
    try:
        subprocess.run(cmd, check=True)
        print("Query completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error running query: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        # Clean up temporary audio file
        try:
            Path(wav_path).unlink()
            print(f"Cleaned up temporary file: {wav_path}")
        except Exception as e:
            print(f"Could not clean up temporary file {wav_path}: {e}")


# -------------------
# Main
# -------------------
if __name__ == "__main__":
    print("Voice RAG Assistant with QdrantDB")
    print("=" * 50)
    print("Make sure you have already indexed documents using the 'index' command.")
    print("Ensure QdrantDB is running and accessible.")
    print("=" * 50)
    
    try:
        input("Press Enter and start speaking your question...")
        wav_file = record_audio()
        ask_audio_query(wav_file)
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure all dependencies are installed and QdrantDB is running.")
