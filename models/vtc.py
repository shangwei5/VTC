"""VTC: Visual Token Cycle detector.

Eight frames pass through a shared MobileNetV3-Small and a 1x1 projection,
giving 49 tokens of 128 dimensions per frame. For every frame pair at strides
1, 2, and 4, ten statistics of the token correspondence are computed; their
mean and standard deviation over frame pairs form a 60-dimensional
representation that a small MLP classifies.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class Backbone(nn.Module):
    """MobileNetV3-Small features. The early layers can be frozen, with their
    BatchNorm statistics fixed, while the last stage keeps training."""

    LAST_STAGE_START = 9

    def __init__(self, pretrained=True):
        super().__init__()
        weights = (models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
                   if pretrained else None)
        features = models.mobilenet_v3_small(weights=weights).features
        self.frozen_features = nn.Sequential(
            *list(features[:self.LAST_STAGE_START]))
        self.last_stage = nn.Sequential(
            *list(features[self.LAST_STAGE_START:]))
        self.freeze_early = False

    def set_freeze_early(self, freeze):
        self.freeze_early = freeze
        self.frozen_features.requires_grad_(not freeze)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_early:
            self.frozen_features.eval()
        return self

    def forward(self, frames):
        if self.freeze_early:
            with torch.no_grad():
                features = self.frozen_features(frames)
        else:
            features = self.frozen_features(frames)
        return self.last_stage(features)


def _mean_std(values, dim):
    std = (values.var(dim=dim, unbiased=False).clamp_min(0.0) + 1e-8).sqrt()
    return values.mean(dim=dim), std


class CorrespondenceDescriptor(nn.Module):
    """Ten statistics per frame pair, summarized over pairs per stride."""

    def __init__(self, in_dim=576, embed_dim=128, num_frames=8,
                 temperature=0.07, strides=(1, 2, 4)):
        super().__init__()
        self.num_frames = num_frames
        self.temperature = temperature
        self.strides = tuple(strides)
        self.projection = nn.Sequential(
            nn.Conv2d(in_dim, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
        )
        self.out_dim = 2 * len(self.strides) * 10

    @staticmethod
    def _coordinates(height, width, device, dtype):
        y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
        x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
        return torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)

    def _pair_statistics(self, source, target, coordinates):
        similarity = torch.matmul(source, target.transpose(-1, -2))
        forward = F.softmax(similarity / self.temperature, dim=-1)
        backward = F.softmax(
            similarity.transpose(-1, -2) / self.temperature, dim=-1)
        cycle = torch.matmul(forward, backward)

        # Round-trip return.
        diagonal = cycle.diagonal(dim1=-2, dim2=-1)
        return_mean, return_std = _mean_std(diagonal, -1)
        return_nll = -diagonal.clamp_min(1e-8).log().mean(dim=-1)
        tokens = source.shape[-2]
        identity = torch.arange(tokens, device=source.device)
        return_accuracy = (cycle.argmax(dim=-1) == identity.view(1, 1, -1)
                           ).to(source.dtype).mean(dim=-1)

        # Transport entropy.
        scale = max(math.log(tokens), 1.0)
        forward_entropy = -(forward.clamp_min(1e-8).log() * forward
                            ).sum(dim=-1).mean(dim=-1) / scale
        backward_entropy = -(backward.clamp_min(1e-8).log() * backward
                             ).sum(dim=-1).mean(dim=-1) / scale

        # Match similarity of the best forward match.
        match = forward.argmax(dim=-1)
        best_similarity = similarity.gather(-1, match.unsqueeze(-1)).squeeze(-1)
        similarity_mean, similarity_std = _mean_std(best_similarity, -1)

        # Motion residual: displacement of the best match minus its median.
        matched = torch.gather(
            coordinates, 2, match.unsqueeze(-1).expand(-1, -1, -1, 2))
        displacement = matched - coordinates
        camera = displacement.median(dim=-2).values.unsqueeze(-2)
        residual = (displacement - camera).norm(dim=-1)
        residual_mean, residual_std = _mean_std(residual, -1)

        return torch.stack([
            return_mean, return_std, return_nll, return_accuracy,
            forward_entropy, backward_entropy,
            similarity_mean, similarity_std,
            residual_mean, residual_std,
        ], dim=-1)

    def forward(self, feature_maps):
        projected = self.projection(feature_maps)
        _, channels, height, width = projected.shape
        batch = projected.shape[0] // self.num_frames
        tokens = projected.flatten(2).transpose(1, 2)
        tokens = F.normalize(
            tokens.reshape(batch, self.num_frames, height * width, channels),
            p=2, dim=-1)
        coordinates = self._coordinates(
            height, width, tokens.device, tokens.dtype
        ).view(1, 1, -1, 2).expand(batch, self.num_frames, -1, -1)

        summaries = []
        for stride in self.strides:
            statistics = self._pair_statistics(
                tokens[:, :-stride], tokens[:, stride:],
                coordinates[:, :-stride])
            summaries.extend(_mean_std(statistics, 1))
        return torch.cat(summaries, dim=1)


class Classifier(nn.Module):
    def __init__(self, in_dim, hidden1=64, hidden2=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, descriptor):
        return self.net(descriptor)


class VTC(nn.Module):
    """Input: (B, 8, 3, 224, 224) normalized BGR frames. Output: (B, 1)
    logits; the sigmoid is the probability that the video is generated."""

    def __init__(self, pretrained=True, num_frames=8, chunk_size=64):
        super().__init__()
        self.num_frames = num_frames
        self.chunk_size = chunk_size
        self.backbone = Backbone(pretrained)
        self.descriptor = CorrespondenceDescriptor(num_frames=num_frames)
        self.classifier = Classifier(self.descriptor.out_dim)

    def forward(self, frames):
        batch, length, channels, height, width = frames.shape
        if length != self.num_frames:
            raise ValueError(f'Expected {self.num_frames} frames, got {length}')
        flat = frames.reshape(batch * length, channels, height, width)
        # The backbone runs on chunks of frames, which also sets the
        # BatchNorm batches during training.
        feature_maps = torch.cat([
            self.backbone(flat[start:start + self.chunk_size])
            for start in range(0, len(flat), self.chunk_size)
        ])
        descriptor = self.descriptor(feature_maps)
        if not torch.isfinite(descriptor).all():
            raise FloatingPointError('Non-finite VTC descriptor')
        return self.classifier(descriptor)


def load_checkpoint(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {key[len('module.'):] if key.startswith('module.') else key: value
             for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model
