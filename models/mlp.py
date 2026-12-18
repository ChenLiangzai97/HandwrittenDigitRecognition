from torch import nn


class Model(nn.Sequential):
    def __init__(self, hidden=256):
        super().__init__(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden), nn.ReLU(),
            nn.Linear(hidden, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )
