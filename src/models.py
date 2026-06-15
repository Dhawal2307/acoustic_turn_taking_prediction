import torch
import torch.nn as nn

class AcousticTurnPredictor(nn.Module):
    def __init__(self, input_dim=66, hidden_dim=128):
        super(AcousticTurnPredictor, self).__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=False # Kept False for O(1) streaming!
        )

        # CHANGED: renamed from self.fc to self.classifier
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x, hx=None):
        out, h_next = self.gru(x, hx)
        logits = self.classifier(out) # Updated here too
        return logits.squeeze(-1), h_next