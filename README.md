# VoiceForge — Multilingual TTS with Zero-Shot Voice Cloning

> Clone any voice from a single audio sample and synthesise culturally-localised speech across multiple languages — no fine-tuning required.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]([https://colab.research.google.com/github/YOUR_USERNAME/multilingual-tts/blob/main/notebooks/demo.ipynb](https://colab.research.google.com/drive/11mHIpSwALmFde8V1flYWgI1cakxtyftp?usp=sharing))

---

## Overview

VoiceForge is an end-to-end speech synthesis pipeline that combines zero-shot voice cloning, vector-cached speaker embeddings, and LLM-driven cultural localisation to produce natural-sounding multilingual audio from a single reference recording.

Given one WAV file, the system generates the same story spoken in **English, Hindi, German, and Spanish** — in the original speaker's voice — with each language version adapted for its target culture rather than translated word-for-word.

---

## Key features

- **Zero-shot voice cloning** — no model fine-tuning or training data needed; one reference WAV is enough
- **Persistent embedding cache** — speaker embeddings are extracted once and stored in ChromaDB; all subsequent runs skip WAV processing entirely
- **Cultural localisation** — Gemini adapts idioms, names, and cultural references per language rather than producing literal translations
- **Emotion-conditioned synthesis** — register multiple voice profiles (e.g. calm vs. excited) and switch between them at inference time
- **Device agnostic** — runs on CUDA GPU or CPU with no code changes

---

## Architecture

```
AkashVoice.wav  (one-time)
       │
       ▼
 XTTS-v2  get_conditioning_latents()
       │
       ├──► gpt_cond_latent   (prosody / speech style)  ──┐
       └──► speaker_embedding (voice identity)            ├──► ChromaDB persistent cosine space
                                                          │    
                                                   ( fast retrieval )  
                                                          │
               ┌──────────────────────────────────────────┘
               │
 Story (EN) ──► Gemini  ──► Localised text (HI / DE / ES)
               │
               ▼
   model.inference(text, language, gpt_cond_latent, speaker_embedding)
               │
               ▼
   story_en.wav   story_hi.wav   story_de.wav   story_es.wav
         └──────────────────────────────────────────┘
                    24 kHz  ·  int16 PCM
```

**Core components:**

| Component | Role |
|---|---|
| [XTTS-v2](https://github.com/coqui-ai/TTS) | Zero-shot multilingual TTS model (17 languages) |
| [ChromaDB](https://www.trychroma.com/) | Persistent vector store for speaker embeddings |
| [Gemini](https://ai.google.dev/) | Cultural localisation of source text |
| `model.inference()` | Low-level synthesis call; accepts tensors directly, no WAV needed |

---

## Project structure

```
multilingual-tts-storyteller/
├── src/
│   ├── __init__.py           # Public package API
│   ├── voice_registry.py     # ChromaDB register / retrieve / list voices
│   ├── synthesis.py          # model.inference() wrapper + WAV writer
│   ├── text_adaptation.py    # Gemini cultural localisation
│   └── pipeline.py           # Orchestration: main() + emotion_demo()
├── notebooks/
│   └── demo.ipynb            # Colab demo notebook
├── sample_voice/            # Optional: committed sample outputs
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/RVDhanushkumar/multilingual-tts-storyteller.git
cd multilingual-tts-storyteller
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure environment**
```bash
cp .env.example .env
```
Edit `.env` and add your Gemini API key:
```
GEMINI_KEY=your_gemini_api_key_here
```

**4. Add your reference voice**

Place a clean WAV recording (5–30 seconds, minimal background noise) in the project root:
```
sample_voice/
└── AkashVoice.wav
```

---

## Usage

**Run the full pipeline**
```bash
cd src
python pipeline.py
```

Output WAVs are written to `./story_audio/`:
```
story_audio/
├── story_en.wav
├── story_hi.wav
├── story_de.wav
└── story_es.wav
```

The first run downloads the XTTS-v2 model (~1.8 GB) and extracts speaker embeddings. Every subsequent run loads embeddings directly from ChromaDB — no WAV processing, no re-download.

**Register a new voice**
```python
from src import register_voice, get_chroma_collection

collection = get_chroma_collection()
register_voice(model, "alice", "alice_voice.wav", collection)
```

---


## Requirements

- Python 3.9+
- CUDA GPU recommended (CPU supported but significantly slower)
- Gemini API key — [get one free](https://aistudio.google.com/app/apikey)
- ~1.8 GB disk space for the XTTS-v2 model weights (downloaded automatically on first run)

---

## License

MIT
