import os
import sys
import torch
import torchaudio

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.model import AcousticTurnPredictor
from src.dsp import AcousticProsodyExtractor

class VoicePipelineCoordinator:
    def __init__(self, model_checkpoint, decision_threshold=0.40, consecutive_frames_required=5):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.threshold = decision_threshold
        self.consecutive_frames_required = consecutive_frames_required

        # Initialize Acoustic Engine
        self.extractor = AcousticProsodyExtractor(sampling_rate=16000)
        self.turn_model = AcousticTurnPredictor(input_dim=66, hidden_dim=128).to(self.device)
        self.turn_model.load_state_dict(torch.load(model_checkpoint, map_location=self.device))
        self.turn_model.eval()

        self.reset_stream_state()

    def reset_stream_state(self):
        """Resets the GRU cache, audio tracking buffers, and smoothing counters."""
        self.hx = torch.zeros(2, 1, 128).to(self.device)
        self.frame_counter = 0
        self.high_confidence_streak = 0  # Hysteresis counter

    def process_incoming_frame(self, frame_features):
        """
        Evaluates a single 10ms frame feature map vector with hysteresis smoothing.
        """
        self.frame_counter += 1
        input_tensor = frame_features.unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, self.hx = self.turn_model(input_tensor, hx=self.hx)
            prob = torch.sigmoid(logits).item()

        # PRODUCTION FILTER HOOK
        if prob > self.threshold:
            self.high_confidence_streak += 1
        else:
            self.high_confidence_streak = max(0, self.high_confidence_streak - 1) # Soft decay

        # Trigger downstream ONLY if the turn shift signature is sustained
        if self.high_confidence_streak >= self.consecutive_frames_required:
            return True, prob

        return False, prob

    def trigger_downstream_pipeline(self):
        print("\n" + "="*50)
        print("[PIPELINE TRIGGER] Confirmed Turn Yield (Sustained Signature Detected)")
        print(f" -> Routing {self.frame_counter * 10}ms audio chunk to downstream pipelines.")
        print("="*50 + "\n")
        self.reset_stream_state()

if __name__ == "__main__":
    CHECKPOINT = "best_frame_turn_predictor.pt"
    TEST_AUDIO = "test_sample.wav"

    if not os.path.exists(CHECKPOINT):
        print("Missing checkpoint weights file.")
        sys.exit(1)

    pipeline = VoicePipelineCoordinator(model_checkpoint=CHECKPOINT)
    waveform, sr = torchaudio.load(TEST_AUDIO)
    full_sequence = pipeline.extractor.__call__(waveform[0:1, :])

    print("Simulating execution loop...")
    for idx in range(full_sequence.shape[0]):
        is_turn_ended, turn_prob = pipeline.process_incoming_frame(full_sequence[idx, :])
        if is_turn_ended:
            pipeline.trigger_downstream_pipeline()
            break
    else:
        print("\nStream finished: No transition forced.")