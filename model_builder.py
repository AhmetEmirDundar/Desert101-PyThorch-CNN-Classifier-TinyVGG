
from torch import nn
import torch

class Desert101Model(nn.Module):
    """
    Contains PyTorch model code to instantiate a TinyVGG model from the CNN Explainer website.
    """
    def __init__(self, input_shape: int, hidden_unit: int, output_shape: int):
        super().__init__()
        self.layer_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_unit, padding=1, stride=1, kernel_size=(3,3)),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_unit, out_channels=hidden_unit, padding=1, stride=1, kernel_size=(3,3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_unit, out_channels=hidden_unit, padding=1, stride=1, kernel_size=(3,3)),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_unit, out_channels=hidden_unit, padding=1, stride=1, kernel_size=(3,3)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_unit * 16 * 16, out_features=output_shape)
        )

    def forward(self,x):
        return self.classifier(self.layer_block_2(self.layer_block_1(x)))