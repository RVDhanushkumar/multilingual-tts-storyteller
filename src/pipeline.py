import os
import torch

os.environ["COQUI_TOS_AGREED"] = "1"

from TTS.api import TTS
from TTS.tts.models.xtts import Xtts

from voice_registry import get_chroma_collection, register_voice, get_voice, list_voices
from synthesis import synthesize
from text_adaptation import adapt_story


STORY = (
    "The old lighthouse keeper had not spoken to anyone in years. "
    "But that night, when the storm finally broke, he heard a knock at the door."
)

TARGET_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "de": "German",
    "es": "Spanish",
}

REFERENCE_WAV = "./sample_voice/AkashVoice.wav"  
VOICE_NAME = "akash"
OUTPUT_DIR = "story_audio"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model() -> Xtts:
    """Load XTTS-v2 via the TTS wrapper and unwrap the low-level Xtts model."""
    print("Loading XTTS-v2 (first run downloads ~1.8 GB)...")
    tts_wrapper = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEVICE)
    model: Xtts = tts_wrapper.synthesizer.tts_model
    model.eval()
    return model



def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model     = load_model()
    collection = get_chroma_collection()
    print(f"[ChromaDB] Connected. Voices: {list_voices(collection) or '(none yet)'}")

    register_voice(model, VOICE_NAME, REFERENCE_WAV, collection)

    print(f"\n[ChromaDB] Loading cached embeddings for '{VOICE_NAME}'...")
    gpt_cond_latent, speaker_embedding = get_voice(VOICE_NAME, collection, DEVICE)
    print("  ✓ Embeddings loaded from ChromaDB.")

    for code, label in TARGET_LANGUAGES.items():
        print(f"\n[{label}] adapting text...")
        text = adapt_story(STORY, code)
        print(f"[{label}] {text[:120]}{'...' if len(text) > 120 else ''}")

        out_path = os.path.join(OUTPUT_DIR, f"story_{code}.wav")
        print(f"[{label}] synthesizing -> {out_path}")
        synthesize(model, text, code, gpt_cond_latent, speaker_embedding, out_path)

    print(f"\nDone. Audio saved to ./{OUTPUT_DIR}/")

if __name__ == "__main__":
    main()