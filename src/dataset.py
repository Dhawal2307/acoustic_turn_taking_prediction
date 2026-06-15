import os
import httpx

# ==============================================================================
# CRITICAL NETWORKING PATCHES (DO NOT REMOVE - PREVENTS STREAMING ERRORS)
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
from torch.utils.data import IterableDataset, DataLoader
from datasets import load_dataset
from src.dsp import AcousticProsodyExtractor

class StreamingTurnDataset(IterableDataset):
    def __init__(self, split="train", sample_rate=16000):
        super().__init__()
        self.sample_rate = sample_rate
        self.extractor = AcousticProsodyExtractor(sampling_rate=sample_rate)
        self.label_map = {"hold": 0, "shift": 1}
        self.requested_split = split

        self.dataset = load_dataset(
            "Krisp-AI/turn-taking-test-v1",
            split="test",
            streaming=True
        ).shuffle(buffer_size=500, seed=42)

    def __iter__(self):
        for idx, sample in enumerate(self.dataset):
            is_val_sample = (idx % 5 == 0)
            if self.requested_split == "train" and is_val_sample:
                continue
            if self.requested_split == "val" and not is_val_sample:
                continue

            # Extract audio features
            audio_data = sample['audio']
            if hasattr(audio_data, "get_all_samples"):
                waveform = audio_data.get_all_samples().data
            elif isinstance(audio_data, dict):
                waveform = audio_data['array']
            else:
                waveform = audio_data

            if isinstance(waveform, torch.Tensor):
                waveform = waveform.to(dtype=torch.float32)
            else:
                waveform = torch.tensor(waveform, dtype=torch.float32)

            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            elif waveform.ndim == 2:
                waveform = waveform[0:1, :]

            with torch.no_grad():
                features = self.extractor.__call__(waveform) # Shape: (Time, 66)

            num_frames = features.shape[0]
            raw_label = sample['label']
            if isinstance(raw_label, str):
                label_val = self.label_map[raw_label.lower().strip()]
            else:
                label_val = int(raw_label)

            # Create a Frame-Level Target Array
            # For a shift case (1), the shift transition naturally occurs at the tail-end
            # of the conversational window. We mark the final 30% of frames as the shift target zone.
            frame_labels = torch.zeros(num_frames, dtype=torch.float32)
            if label_val == 1:
                shift_start_idx = int(num_frames * 0.7)
                frame_labels[shift_start_idx:] = 1.0

            yield features, frame_labels


class AcousticCollate:
    def __call__(self, batch):
        features, labels = zip(*batch)
        max_time_steps = max([f.shape[0] for f in features])

        padded_features = []
        padded_labels = []

        for f, l in zip(features, labels):
            current_time_steps = f.shape[0]
            pad_needed = max_time_steps - current_time_steps

            if pad_needed > 0:
                # Pad features with 0.0
                f_padded = torch.nn.functional.pad(f, (0, 0, 0, pad_needed), mode='constant', value=0.0)
                # Pad frame labels with -1.0 to represent a masking token we ignore during loss calculations
                l_padded = torch.nn.functional.pad(l, (0, pad_needed), mode='constant', value=-1.0)

                padded_features.append(f_padded)
                padded_labels.append(l_padded)
            else:
                padded_features.append(f)
                padded_labels.append(l)

        batched_features = torch.stack(padded_features, dim=0)
        batched_labels = torch.stack(padded_labels, dim=0)

        return batched_features, batched_labels


def get_dataloader(split="train", batch_size=16):
    dataset = StreamingTurnDataset(split=split)
    dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=AcousticCollate())
    return dataloader