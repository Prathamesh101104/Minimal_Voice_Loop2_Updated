import os
import requests
import base64
import io
import wave
import numpy as np
import soxr
from dotenv import load_dotenv

load_dotenv(r"c:\Users\Prathamesh\OneDrive\Desktop\Desktop_Files\Minimal_Voice_Loop_3\Vobiz-X-Pipecat\.env")
sarvam_key = os.getenv("SARVAM_API_KEY")
assets_dir = r"c:\Users\Prathamesh\OneDrive\Desktop\Desktop_Files\Minimal_Voice_Loop_3\Vobiz-X-Pipecat\assets"
os.makedirs(assets_dir, exist_ok=True)

items = [
    {
        "filename": "ivr_select_lang_8k.wav",
        "text": "मराठीसाठी १ दाबा. हिंदी के लिए २ दबाएं. For English, press 3.",
        "lang": "hi-IN",
        "speaker": os.getenv("SARVAM_VOICE", "rupali"),
    },
    {
        "filename": "greeting_mr_8k.wav",
        "text": "नमस्कार! निंबस मध्ये आपले स्वागत आहे. आज मी आपल्याला कशी मदत करू शकतो?",
        "lang": "mr-IN",
        "speaker": os.getenv("SARVAM_VOICE_MR", "rupali"),
    },
    {
        "filename": "greeting_hi_8k.wav",
        "text": "नमस्ते! निंबस में आपका स्वागत है। आज मैं आपकी क्या मदद कर सकता हूँ?",
        "lang": "hi-IN",
        "speaker": os.getenv("SARVAM_VOICE_HI", "rupali"),
    },
    {
        "filename": "greeting_8k.wav",
        "text": "Hello! Welcome to Nimbus. How can I help you today?",
        "lang": "en-IN",
        "speaker": os.getenv("SARVAM_VOICE_EN", "rupali"),
    },
    {
        "filename": "thank_you_mr_8k.wav",
        "text": "निंबसशी संपर्क साधल्याबद्दल धन्यवाद. आपला दिवस शुभ असो!",
        "lang": "mr-IN",
        "speaker": os.getenv("SARVAM_VOICE_MR", "rupali"),
    },
    {
        "filename": "thank_you_hi_8k.wav",
        "text": "निंबस में कॉल करने के लिए धन्यवाद। आपका दिन शुभ हो! अलविदा।",
        "lang": "hi-IN",
        "speaker": os.getenv("SARVAM_VOICE_HI", "rupali"),
    },
    {
        "filename": "thank_you_8k.wav",
        "text": "Thank you for calling Nimbus. Have a wonderful day! Goodbye.",
        "lang": "en-IN",
        "speaker": os.getenv("SARVAM_VOICE_EN", "rupali"),
    },
]

url = "https://api.sarvam.ai/text-to-speech"
headers = {"api-subscription-key": sarvam_key, "Content-Type": "application/json"}

for item in items:
    fname = item["filename"]
    print(f"Generating {fname}...")
    payload = {
        "inputs": [item["text"]],
        "target_language_code": item["lang"],
        "speaker": item["speaker"],
        "model": "bulbul:v3",
        "enable_preprocessing": True,
    }
    res = requests.post(url, headers=headers, json=payload)
    if res.status_code != 200:
        print(f"Error generating {fname}: {res.status_code} {res.text}")
        continue

    audio_bytes = base64.b64decode(res.json()["audios"][0])
    with wave.open(io.BytesIO(audio_bytes), "rb") as w_in:
        in_rate = w_in.getframerate()
        raw_pcm = w_in.readframes(w_in.getnframes())
        samples = np.frombuffer(raw_pcm, dtype=np.int16)

    # Resample to 8000Hz mono PCM
    resampled = soxr.resample(samples, in_rate=in_rate, out_rate=8000, quality="HQ")
    resampled_int16 = np.clip(resampled, -32768, 32767).astype(np.int16)

    out_path = os.path.join(assets_dir, fname)
    with wave.open(out_path, "wb") as w_out:
        w_out.setnchannels(1)
        w_out.setsampwidth(2)
        w_out.setframerate(8000)
        w_out.writeframes(resampled_int16.tobytes())

    print(f"Saved {fname}: {len(resampled_int16.tobytes())} bytes ({len(resampled_int16)/8000:.2f}s)")

print("All assets generated successfully!")
