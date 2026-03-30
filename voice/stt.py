"""
Speech-to-Text (STT)
Uses Groq Whisper to transcribe audio bytes to text.
"""

import os
import tempfile
import logging
from groq import Groq

logger     = logging.getLogger("stt")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client  = Groq(api_key=GROQ_API_KEY)


def transcribe_audio(audio_bytes: bytes, mime_type: str = "audio/wav") -> str:
    """
    Transcribe audio bytes to text using Groq Whisper.

    Args:
        audio_bytes: Raw audio data from the mic recorder
        mime_type:   MIME type of the audio (default wav)

    Returns:
        Transcribed text string, or empty string on failure
    """
    if not audio_bytes:
        return ""

    # Determine file extension from mime type
    ext_map = {
        "audio/wav":  ".wav",
        "audio/webm": ".webm",
        "audio/mp4":  ".mp4",
        "audio/ogg":  ".ogg",
        "audio/mpeg": ".mp3",
    }
    ext = ext_map.get(mime_type, ".wav")

    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        with open(tmp_path, "rb") as f:
            transcription = groq_client.audio.transcriptions.create(
                file=(f"audio{ext}", f, mime_type),
                model="whisper-large-v3",
                language="en",
            )

        os.unlink(tmp_path)
        return transcription.text.strip()

    except Exception as exc:
        logger.error("Transcription failed: %s", exc)
        return ""
