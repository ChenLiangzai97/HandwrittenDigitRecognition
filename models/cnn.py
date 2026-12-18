from torch import nn


class Model(nn.Sequential):
    def __init__(self, channels=16):
        c = channels
        super().__init__(
            nn.Conv2d(1, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c, 2 * c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(2 * c * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, 10),
        )
