"""A compact 1D-CNN that regresses Remaining Useful Life from a window of sensor
readings, with dropout that is deliberately kept active at inference so the same
network gives a Monte-Carlo-dropout uncertainty estimate (mean and standard
deviation over repeated stochastic forward passes).
"""
import torch
import torch.nn as nn


class RULCNN(nn.Module):
    def __init__(self, n_channels, win, p_drop=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, 32, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(p_drop)
        self.head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (B, win, C) -> (B, C, win)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = torch.max(x, dim=2).values      # global pool over time
        x = self.drop(x)
        return self.head(x).squeeze(-1)      # (B,)

    @torch.no_grad()
    def mc_predict(self, x, passes=50):
        """Monte-Carlo dropout: returns (mean, std) over `passes` stochastic runs."""
        self.train()                         # keep dropout ON
        preds = torch.stack([self.forward(x) for _ in range(passes)], dim=0)
        self.eval()
        return preds.mean(0), preds.std(0)
