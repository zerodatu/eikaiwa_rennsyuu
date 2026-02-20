import time
import json
import wave
import numpy as np
import sounddevice as sd
import requests
from faster_whisper import WhisperModel

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "neural-chat:7b"  # 例 你的に入ってる名前に合わせてね
VOICEVOX_URL = "http://127.0.0.1:50021"
VOICEVOX_SPEAKER = 1          # 好きな話者IDにしてOK

SYSTEM_PROMPT = """
You are an English conversation tutor.
Rules:
- Speak in English by default, 1-3 short sentences.
- If the user is stuck or asks in Japanese, give a brief Japanese hint, then continue in English.
- After your reply, add one natural rephrase starting with: Rephrase:
- If the user's English is incorrect, correct it gently in one line starting with: Fix:
"""

def record_wav(path: str, seconds: float = 5.0, sr: int = 16000):
    print(f"Recording {seconds:.1f}s... speak now")
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio_i16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_i16.tobytes())

def stt(model: WhisperModel, wav_path: str) -> str:
    segments, _info = model.transcribe(wav_path, language="en")
    text = "".join(seg.text for seg in segments).strip()
    return text

# def ollama_chat(user_text: str) -> str:
#     payload = {
#         "model": OLLAMA_MODEL,
#         "messages": [
#             {"role": "system", "content": SYSTEM_PROMPT},
#             {"role": "user", "content": user_text},
#         ],
#         "stream": False,
#     }
#     r = requests.post(OLLAMA_URL, json=payload, timeout=120)
#     r.raise_for_status()
#     data = r.json()
#     return data["message"]["content"].strip()

def ollama_chat(user_text: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
    }

    r = requests.post(OLLAMA_URL, json=payload, timeout=120)

    print("Ollama status:", r.status_code)
    if not r.ok:
        print("Ollama body:", r.text)   # ←ここが超重要
        r.raise_for_status()

    data = r.json()
    return data["message"]["content"].strip()

def voicevox_tts(text: str) -> bytes:
    q = requests.post(
        f"{VOICEVOX_URL}/audio_query",
        params={"text": text, "speaker": VOICEVOX_SPEAKER},
        timeout=30,
    )
    q.raise_for_status()
    synth = requests.post(
        f"{VOICEVOX_URL}/synthesis",
        params={"speaker": VOICEVOX_SPEAKER},
        data=q.content,
        headers={"Content-Type": "application/json"},
        timeout=60,
    )
    synth.raise_for_status()
    return synth.content  # wav bytes

def play_wav_bytes(wav_bytes: bytes):
    import io
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        audio = wf.readframes(n)
        audio_i16 = np.frombuffer(audio, dtype=np.int16)
        audio_f32 = (audio_i16.astype(np.float32) / 32767.0)
        sd.play(audio_f32, sr)
        sd.wait()

def main():
    model = WhisperModel("small", device="cpu", compute_type="int8")
    print("Ready  Enterで録音開始  Ctrl+Cで終了")

    while True:
        input()
        wav_path = "input.wav"
        record_wav(wav_path, seconds=5.0)

        user_text = stt(model, wav_path)
        if not user_text:
            print("Heard nothing  try again")
            continue

        print("You:", user_text)
        reply = ollama_chat(user_text)
        print("AI:", reply)

        wav = voicevox_tts(reply)
        play_wav_bytes(wav)

if __name__ == "__main__":
    main()