import numpy as np
import torch
import scipy.io.wavfile

from TTS.tts.models.xtts import Xtts

SAMPLE_RATE = 24_000 


def synthesize(
    model: Xtts,
    text: str,
    language: str,
    gpt_cond_latent: torch.Tensor,
    speaker_embedding: torch.Tensor,
    out_path: str,
    temperature: float = 0.7,
) -> None:
    """
    Generate audio using pre-computed speaker embeddings and write to disk.

    Uses model.inference() — the correct low-level call that accepts
    gpt_cond_latent and speaker_embedding directly, with no WAV file needed.

    Do NOT use model.synthesize() here — it internally calls clone_voice()
    which requires speaker_wav and raises RuntimeError when it's None.

    Args:
        model:             Loaded Xtts model instance.
        text:              Text to synthesise.
        language:          BCP-47 language code, e.g. "en", "hi", "de", "es".
        gpt_cond_latent:   GPT conditioning tensor (speech style / prosody).
        speaker_embedding: Speaker identity tensor (voice timbre).
        out_path:          Destination .wav file path.
        temperature:       Sampling temperature for the autoregressive decoder.
                           Lower = more stable, higher = more expressive.
    """
    out = model.inference(
        text,
        language,
        gpt_cond_latent,
        speaker_embedding,
        temperature=temperature,
    )

    # out["wav"] is a float32 numpy array normalised to [-1, 1] at 24 kHz
    wav = np.array(out["wav"])
    wav_int16 = (wav * 32767).clip(-32768, 32767).astype(np.int16)
    scipy.io.wavfile.write(out_path, SAMPLE_RATE, wav_int16)