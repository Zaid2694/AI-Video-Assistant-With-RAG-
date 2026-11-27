import whisper
import os
import requests
from pydub import AudioSegment


WHISPER_MODEL= os.getenv("WHISPER_MODEL","small")

_model=None

SARVAM_API_KEY=os.getenv("SARVAM_API_KEY")
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL="https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v3")


def load_model():
    global _model
    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")
    return _model

def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()
    result = model.transcribe(chunk_path, task="transcribe")
    return result["text"]

def _send_to_sarvam(piece_path: str) -> str:
    """
    Yeh function audio file ko Sarvam API par bhejta hai.
    (Aapko API endpoint aur headers Sarvam ki documentation ke hisaab se update karne honge)
    """
    # Note: this  placeholder API call hai. Sarvam docs  exact URL/params check .
    url = "https://api.sarvam.ai/speech-to-text" 
    headers = {"api-subscription-key": SARVAM_API_KEY}
    
    try:
        with open(piece_path, "rb") as audio_file:
            files = {"file": (os.path.basename(piece_path), audio_file, "audio/wav")}
            data = {"model": SARVAM_MODEL, "mode": "translate"}
            
            response = requests.post(url, headers=headers, files=files, data=data)
            
        if not response.ok:
            print(f"\n❌ Sarvam returned {response.status_code}")
            print(f"Response body: {response.text}\n")
            response.raise_for_status()

        return response.json().get("transcript", "")
        
    except Exception as e:
        print(f"API Call me error aaya: {e}")
        return ""

def transcribe_chunk_sarvam(chunk_path: str) -> str:
    """
    Sarvam sync API only accepts ≤30s audio. We split this chunk into
    25-second pieces, send each separately, and join the transcripts.
    """
    # 1. Check API Key
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    # 2. Load Audio
    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    # 3. Loop through chunks
    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} processing...")
            # API call aur text append
            full_text += _send_to_sarvam(piece_path) + " "
        finally:
            # 4. Cleanup (Temporary file delete karna zaroori hai)
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()




def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english -> Whisper (local model)
    - hinglish -> Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)

def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = ""
    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()
