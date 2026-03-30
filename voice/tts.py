"""
Text-to-Speech (TTS)
Converts LLM response text to audio bytes using gTTS.
Free, no API key needed, works offline-ish.
"""

import io
import logging
from gtts import gTTS

logger = logging.getLogger("tts")


def synthesize_speech(text: str, lang: str = "en") -> bytes:
    """
    Convert text to speech audio bytes using gTTS.

    Args:
        text: Text to convert to speech
        lang: Language code (default English)

    Returns:
        MP3 audio as bytes, or empty bytes on failure
    """
    if not text or not text.strip():
        return b""

    try:
        tts    = gTTS(text=text, lang=lang, slow=False)
        buffer = io.BytesIO()
        tts.write_to_fp(buffer)
        buffer.seek(0)
        return buffer.read()

    except Exception as exc:
        logger.error("TTS synthesis failed: %s", exc)
        return b""
