"""Mild training-only SpecAugment with independent masks per sample."""
import torch

class SpecAugment(torch.nn.Module):
    def __init__(self, frequency_mask=8, time_mask=24, probability=0.5):
        super().__init__()
        self.frequency_mask = frequency_mask
        self.time_mask = time_mask
        self.probability = probability

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError('Expected (batch, channel, mel, time).')
        if not self.training:
            return x
        result = x.clone()
        height, width = x.shape[-2:]
        for sample in result:
            if torch.rand(()).item() >= self.probability:
                continue
            frequency = torch.randint(0, min(height, self.frequency_mask) + 1, ()).item()
            duration = torch.randint(0, min(width, self.time_mask) + 1, ()).item()
            f0 = torch.randint(0, height - frequency + 1, ()).item()
            t0 = torch.randint(0, width - duration + 1, ()).item()
            sample[:, f0:f0 + frequency, :] = 0
            sample[:, :, t0:t0 + duration] = 0
        return result
