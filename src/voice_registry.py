import json
import numpy as np
import torch
import chromadb
from chromadb.config import Settings

from TTS.tts.models.xtts import Xtts

CHROMA_DB_PATH = "./chroma_voice_db"


def get_chroma_collection():
    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name="speaker_embeddings",
        metadata={"hnsw:space": "cosine"},
    )


def _tensor_to_list(t: torch.Tensor) -> list:
    return t.squeeze().cpu().float().numpy().tolist()

def _list_to_tensor(lst: list, shape: tuple, device: str) -> torch.Tensor:
    return torch.tensor(lst, dtype=torch.float32).reshape(shape).to(device)


def register_voice(model: Xtts, voice_name: str, wav_path: str, collection) -> None:
    """Extract embeddings from wav_path and store in ChromaDB. Skips if already stored."""
    if collection.get(ids=[voice_name])["ids"]:
        print(f"[ChromaDB] Voice '{voice_name}' already registered — skipping extraction.")
        return

    print(f"[ChromaDB] Extracting speaker embedding from '{wav_path}'...")

    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[wav_path]
    )

    gpt_shape = list(gpt_cond_latent.shape)
    spk_shape = list(speaker_embedding.shape)

    metadata = {
        "voice_name": voice_name,
        "wav_source": wav_path,
        "gpt_cond_latent": json.dumps(_tensor_to_list(gpt_cond_latent)),
        "gpt_cond_shape": json.dumps(gpt_shape),
        "speaker_embedding": json.dumps(_tensor_to_list(speaker_embedding)),
        "speaker_shape": json.dumps(spk_shape),
    }

    # Store speaker_embedding as the searchable vector (enables cosine similarity search)
    spk_vector = np.array(_tensor_to_list(speaker_embedding), dtype=np.float32).flatten().tolist()

    collection.upsert(
        ids=[voice_name],
        embeddings=[spk_vector],
        metadatas=[metadata],
        documents=[f"Speaker profile: {voice_name}"],
    )
    print(f"[ChromaDB] Stored '{voice_name}' | "
          f"gpt_cond_latent={gpt_shape} | speaker_embedding={spk_shape}")


def get_voice(voice_name: str, collection, device: str):
    """Return (gpt_cond_latent, speaker_embedding) tensors from ChromaDB."""
    result = collection.get(ids=[voice_name], include=["metadatas"])
    if not result["ids"]:
        raise KeyError(
            f"Voice '{voice_name}' not found in ChromaDB. "
            "Call register_voice() first."
        )
    meta = result["metadatas"][0]

    gpt_cond_latent = _list_to_tensor(
        json.loads(meta["gpt_cond_latent"]),
        tuple(json.loads(meta["gpt_cond_shape"])),
        device,
    )
    speaker_embedding = _list_to_tensor(
        json.loads(meta["speaker_embedding"]),
        tuple(json.loads(meta["speaker_shape"])),
        device,
    )
    return gpt_cond_latent, speaker_embedding


def list_voices(collection) -> list:
    result = collection.get(include=["metadatas"])
    return [m["voice_name"] for m in result["metadatas"]]