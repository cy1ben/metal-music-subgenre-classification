"""Frequency-aware CNN for 15-second log-Mel spectrograms."""

import math

import torch
from torch import nn


def spectral_features(group_norm, time_stride=4):
    layers = [nn.AvgPool2d((2, time_stride))]
    channels = (1, 32, 64, 128, 256)
    for index, (source, target) in enumerate(zip(channels, channels[1:])):
        norm = nn.GroupNorm(8, target) if group_norm else nn.BatchNorm2d(target)
        layers.extend((nn.Conv2d(source, target, 3, padding=1, bias=False), norm, nn.ReLU(inplace=True)))
        if index < 3:
            layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def time_statistics(features):
    values = features.float()
    mean = values.mean(dim=-1)
    spread = values.var(dim=-1, unbiased=False).add(1e-5).sqrt()
    return torch.cat((mean, spread), dim=1).flatten(1)


class SpectralCNN(nn.Module):
    """Preserve frequency bands while pooling the distribution over time."""

    def __init__(self, num_classes=10, dropout=0.25, group_norm=False):
        super().__init__()
        self.features = spectral_features(group_norm)
        self.bands = nn.AdaptiveAvgPool2d((8, None))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(2 * 256 * 8, 256),
                                        nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
                                        nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(time_statistics(self.bands(self.features(x))))


class MultiScaleCNN(nn.Module):
    """Combine intermediate timbre features with deeper spectral and temporal features."""

    def __init__(self, num_classes=10, temporal=False):
        super().__init__()
        features = spectral_features(group_norm=temporal, time_stride=2 if temporal else 4)
        self.intermediate = features[:-3]
        self.deep = features[-3:]
        self.bands = nn.AdaptiveAvgPool2d((4, None))
        self.temporal = nn.Sequential(nn.Conv1d(256 * 4, 128, 1), nn.ReLU(),
                                      nn.Conv1d(128, 128, 5, padding=4, dilation=2),
                                      nn.GroupNorm(8, 128), nn.ReLU()) if temporal else None
        hidden = 2 * 4 * (128 + 256) + (2 * 128 if temporal else 0)
        self.classifier = nn.Sequential(nn.Linear(hidden, 256), nn.LayerNorm(256),
                                        nn.ReLU(), nn.Dropout(0.30), nn.Linear(256, num_classes))

    def forward(self, x):
        intermediate = self.intermediate(x)
        deep = self.bands(self.deep(intermediate))
        summary = [time_statistics(self.bands(intermediate)), time_statistics(deep)]
        if self.temporal is not None:
            summary.append(time_statistics(self.temporal(deep.flatten(1, 2))))
        return self.classifier(torch.cat(summary, dim=1))


def make_spectral_cnn(architecture, num_classes=10):
    if architecture in ("spectral", "spectral_group"):
        return SpectralCNN(num_classes, group_norm=architecture == "spectral_group")
    if architecture in ("spectral_multiscale", "spectral_temporal"):
        return MultiScaleCNN(num_classes, temporal=architecture == "spectral_temporal")
    raise ValueError(f"Unsupported CNN architecture: {architecture}")


class SpectralEnsemble(nn.Module):
    """Pool clip probabilities across independently fitted spectral CNNs."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        log_probabilities = torch.stack([member(x).float().log_softmax(1) for member in self.members])
        return log_probabilities.logsumexp(dim=0) - math.log(len(self.members))
