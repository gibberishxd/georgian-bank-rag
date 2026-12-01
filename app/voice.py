"""Speech in and out, fully local.

STT (speech -> text): Whisper large-v3 via faster-whisper. The smaller
"large-v3-turbo" produced garbage for Georgian in our check, so we pay for the big one.
TTS (text -> speech): Piper with the Georgian voice "natia" (RHVoice data, GPL-3.0).
Meta's MMS-TTS has no Georgian model.
Both models load on first use and stay in memory.
"""
import io
import re
import wave
from functools import lru_cache

from huggingface_hub import hf_hub_download

from app.config import WHISPER_COMPUTE, WHISPER_DEVICE, WHISPER_MODEL

PIPER_REPO = "rhasspy/piper-voices"
PIPER_REVISION = "a2a2ad2739cb8a08e4fca97d6d08cd635d8333b7"   # pinned: same voice every time
PIPER_VOICE = "ka/ka_GE/natia/medium/ka_GE-natia-medium.onnx"


@lru_cache(maxsize=1)
def get_stt():
    from faster_whisper import WhisperModel   # imported lazily: heavy, only needed for voice
    return WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)


@lru_cache(maxsize=1)
def get_tts():
    from piper import PiperVoice
    onnx = hf_hub_download(PIPER_REPO, PIPER_VOICE, revision=PIPER_REVISION)
    hf_hub_download(PIPER_REPO, PIPER_VOICE + ".json", revision=PIPER_REVISION)
    return PiperVoice.load(onnx)


def transcribe(audio: bytes) -> str:
    """Any format ffmpeg/PyAV can read (wav, webm from Chrome, mp4 from Safari)."""
    # language="ka": auto-detection guessed Albanian / 0.46 confidence in our check.
    # beam_size=1 (greedy): same text as beam 5 on our samples, and faster.
    segments, _ = get_stt().transcribe(io.BytesIO(audio), language="ka", beam_size=1,
                                       vad_filter=True)   # skip silence at start/end
    return " ".join(s.text.strip() for s in segments).strip()


def text_for_speech(answer: str) -> str:
    """'100 ლარი [1][2].' -> '100 ლარი.': citation numbers shouldn't be read aloud."""
    return re.sub(r"\s*(\[\d+\])+", "", answer).strip()


def synthesize(text: str) -> bytes:
    """Returns a WAV file (mono, 22,050 Hz). Piper reads digits as Georgian words."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        get_tts().synthesize_wav(text_for_speech(text), w)
    return buf.getvalue()
