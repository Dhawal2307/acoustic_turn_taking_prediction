import os
import sys
import torch
import torchaudio

# Ensure internal root imports work seamlessly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model import AcousticTurnPredictor
from src.dsp import AcousticProsodyExtractor

def simulate_stateless_live_stream(audio_path, model_checkpoint, decision_threshold=0.5):
    # Detect Apple Silicon GPU (MPS) or fallback to CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Initializing $O(1)$ State-Cached Stream Engine on: {device}")

    # 1. Initialize model and load the new unidirectional weights
    extractor = AcousticProsodyExtractor(sampling_rate=16000)
    model = AcousticTurnPredictor(input_dim=66, hidden_dim=128).to(device)
    model.load_state_dict(torch.load(model_checkpoint, map_location=device))
    model.eval()

    # 2. Load and sanitize the local test audio file
    waveform, sample_rate = torchaudio.load(audio_path)
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = resampler(waveform)
    if waveform.shape[0] > 1:
        waveform = waveform[0:1, :]  # Force mono channel map

    print("Extracting acoustic feature sequence map...")
    # Generate the complete feature block once so we can feed it sequentially
    full_feature_sequence = extractor.__call__(waveform).to(device) # Shape: (Total_Frames, 66)
    total_frames = full_feature_sequence.shape[0]

    print(f"--- Streaming Active Loop Started ({total_frames} total frames) ---")

    # 3. Initialize Persistent Hidden State Vector Caching
    # GRU Expects: (num_layers=2, batch_size=1, hidden_dim=128)
    hx = torch.zeros(2, 1, 128).to(device)

    with torch.no_grad():
        for frame_idx in range(total_frames):
            # Isolate EXACTLY ONE frame of data: Shape (Features=66)
            current_frame = full_feature_sequence[frame_idx, :]

            # Format dimensions to match input expectations: (Batch=1, Time=1, Features=66)
            input_tensor = current_frame.unsqueeze(0).unsqueeze(0)

            # Step the GRU forward by one calculation step using the cached state
            logits, hx = model(input_tensor, hx=hx)

            # Calculate rolling trigger probability
            probability = torch.sigmoid(logits).item()
            time_ms = frame_idx * 10

            # Real-time logging logic
            if probability > decision_threshold:
                print(f"[{time_ms:05d}ms] Prob: {probability:.4f} | [!!!] SHIFT DETECTED - Triggering Bot Response")
            else:
                # Print every 10th frame (100ms) to avoid overwhelming terminal buffer
                if frame_idx % 10 == 0:
                    print(f"[{time_ms:05d}ms] Prob: {probability:.4f} | Speaking/Holding...")

if __name__ == "__main__":
    TEST_AUDIO_FILE = "test_sample.wav"
    CHECKPOINT_PATH = "best_frame_turn_predictor.pt"

    if os.path.exists(TEST_AUDIO_FILE) and os.path.exists(CHECKPOINT_PATH):
        simulate_stateless_live_stream(TEST_AUDIO_FILE, CHECKPOINT_PATH)
    else:
        print(f"Error: Missing '{TEST_AUDIO_FILE}' or '{CHECKPOINT_PATH}' in workspace.")