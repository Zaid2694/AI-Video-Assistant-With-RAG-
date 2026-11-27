# AI Video Assistant With RAG

Turn YouTube videos or local audio/video files into structured meeting notes, summaries, action items, key decisions, open questions, and an interactive RAG-powered Q&A chat.

## Features

- **Audio & Video Input:** Supports YouTube URLs (via `yt-dlp`) and local media files converted to mono 16kHz WAV chunks (via `pydub` / FFmpeg).
- **English & Hinglish Transcription:**
  - **English:** Transcribed locally using OpenAI Whisper.
  - **Hinglish:** Processed in short audio segments and translated/transcribed via Sarvam AI (`saaras:v3`).
- **Meeting Intelligence (Groq LLM):** Automatically generates a session title, summary, action items, key decisions, and unresolved questions using `ChatGroq` (`openai/gpt-oss-20b`).
- **RAG Q&A Chat:** Indexes transcript chunks into Chroma using HuggingFace embeddings (`all-MiniLM-L6-v2`) so you can chat with your meeting content.
- **Export:** Copy sections or download the full report as Markdown (`.md`).

## API Keys & Environment Setup

The `.env` file is intentionally **excluded** from this repository to keep secret keys safe. Create your own local `.env` file (or use `.env.example` as a template) with the following keys:

- `GROQ_API_KEY` — Required for LLM summarization, title generation, extraction, and RAG chat via Groq.
- `SARVAM_API_KEY` — Required when selecting `hinglish` for speech-to-text translation via Sarvam AI.
- `WHISPER_MODEL` — Optional (defaults to `small`).

```env
GROQ_API_KEY=your_groq_api_key_here
SARVAM_API_KEY=your_sarvam_api_key_here
WHISPER_MODEL=small
```

## Installation & Run

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env and add your API keys
Copy-Item .env.example .env

# 4. Run Streamlit app
streamlit run app.py
```