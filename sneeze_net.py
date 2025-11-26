import torch
import torch.nn as nn

class SneezeNet(nn.Module):
    def __init__(self, input_height=40, input_width=200):
        """
        SneezeNet for binary sneeze classification

        Args:
            input_height (int): Number of mel bins (40)
            input_width (int): Number of time frames
                For 2-second audio at 16kHz with 10ms hop (160 samples):
                time_frames = (32000 - 480) / 160 ≈ 200
        """
        super().__init__()

        self.input_height = input_height
        self.input_width = input_width

        # Input: (batch, 1, 40, 201)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),  # (batch, 16, 40, 201)
            nn.ReLU(),
            nn.MaxPool2d(2),                  # (batch, 16, 20, 100)
            nn.Conv2d(16, 32, 3, padding=1),  # (batch, 32, 20, 100)
            nn.ReLU(),
            nn.MaxPool2d(2),                  # (batch, 32, 10, 50)
        )

        mel_h = input_height
        mel_w = input_width
        flattened_size = 32 * (mel_h // 4) * (mel_w // 4)

        self.fc = nn.Sequential(
            nn.Linear(flattened_size, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 40, time) -> (batch, 1, 40, time)

        x = self.conv(x)
        x = x.flatten(1)
        x = self.fc(x)

        return torch.sigmoid(x)