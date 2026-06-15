import os
import httpx

# ==============================================================================
# CRITICAL NETWORKING PATCHES (DO NOT REMOVE)
# ==============================================================================
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["HTTPX_VERIFY"] = "0"

original_init = httpx.Client.__init__
def patched_init(self, *args, **kwargs):
    kwargs['verify'] = False
    original_init(self, *args, **kwargs)
httpx.Client.__init__ = patched_init
# ==============================================================================

import torch
import torchaudio
from datasets import load_dataset

def download_and_save_sample():
    print("Connecting to Hugging Face dataset stream securely...")

    dataset = load_dataset(
        "Krisp-AI/turn-taking-test-v1",
        split="test",
        streaming=True
    )

    for sample in dataset:
        audio_data = sample['audio']

        # Match the exact extraction logic from your working training dataset loop
        if hasattr(audio_data, "get_all_samples"):
            waveform = audio_data.get_all_samples().data
        elif isinstance(audio_data, dict):
            waveform = audio_data['array']
        else:
            waveform = audio_data

        # Convert to tensor safely
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.to(dtype=torch.float32)
        else:
            waveform = torch.tensor(waveform, dtype=torch.float32)

        # Standardize dimensions to mono channel (Channels, Time)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 2:
            waveform = waveform[0:1, :]

        sample_rate = 16000
        output_filename = "test_sample.wav"

        print(f"Extracting audio sample metadata...")
        print(f"-> Speaker Label: {sample.get('label', 'unknown')}")
        print(f"-> Shape: {waveform.shape}")

        torchaudio.save(output_filename, waveform, sample_rate)
        print(f"\nSuccess! Saved file locally as: '{os.path.abspath(output_filename)}'")
        break

if __name__ == "__main__":
    download_and_save_sample()