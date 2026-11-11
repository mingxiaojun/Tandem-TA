"""Task frontends -> a branch-independent feature pyramid -> transferable core."""
from pathlib import Path
import torch
from torch import nn
from .blocks_source import (ResidualBlock, DownBlock, ConvGNAct, CrossGatedFusion,
                            TimeFiLM, WindowAttention2d, UpBlock)


class PyramidEncoder(nn.Module):
    def __init__(self, inputs, channels, dropout):
        super().__init__()
        self.stem = ResidualBlock(inputs, channels[0], dropout)
        self.downs = nn.ModuleList(DownBlock(a, b, dropout) for a, b in zip(channels, channels[1:]))

    def forward(self, x):
        features = [self.stem(x)]
        for down in self.downs:
            features.append(down(features[-1]))
        return features


class SingleFrontend(nn.Module):
    def __init__(self, inputs, channels, dropout):
        super().__init__()
        self.encoder = PyramidEncoder(inputs, channels, dropout)

    def forward(self, gfs, terrain, latlon):
        return self.encoder(torch.cat((gfs, terrain, latlon), dim=1))


class ThreeBranchFrontend(nn.Module):
    def __init__(self, gfs_channels, static_channels, channels, branch_channels, dropout):
        super().__init__()
        if len(channels) != len(branch_channels):
            raise ValueError('Feature and branch depths must match')
        self.background = PyramidEncoder(1, branch_channels, dropout)
        self.observation = PyramidEncoder(gfs_channels - 1, branch_channels, dropout)
        self.static = PyramidEncoder(static_channels, branch_channels, dropout)
        self.fusions = nn.ModuleList(CrossGatedFusion(b, c) for b, c in zip(branch_channels, channels))

    def forward(self, gfs, terrain, latlon):
        bg = self.background(gfs[:, :1])
        obs = self.observation(gfs[:, 1:])
        geo = self.static(torch.cat((terrain, latlon), dim=1))
        return [f(a, b, c) for f, a, b, c in zip(self.fusions, bg, obs, geo)]


class SharedBackbone(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), time_channels=6,
                 attention_heads=8, attention_window=8, dropout=0.0):
        super().__init__()
        if time_channels != 6:
            raise ValueError('This project requires the original six time channels')
        channels = tuple(channels)
        if len(channels) < 2 or any(c <= 0 for c in channels):
            raise ValueError('At least two positive feature widths required')
        self.spec = dict(channels=list(channels), time_channels=time_channels,
                         attention_heads=attention_heads, attention_window=attention_window,
                         dropout=dropout, time_encoding='utc_local6_original', version=4,
                         attention_padding='masked',domain='regional',boundary='zero',upsampling='bilinear')
        self.encoder_films = nn.ModuleList(TimeFiLM(time_channels, c) for c in channels)
        self.bottleneck = ResidualBlock(channels[-1], channels[-1], dropout)
        self.bottleneck_attention = WindowAttention2d(channels[-1], attention_heads, attention_window)
        self.bottleneck_film = TimeFiLM(time_channels, channels[-1])
        self.ups = nn.ModuleList(UpBlock(channels[i+1], channels[i], channels[i], dropout)
                                 for i in reversed(range(len(channels)-1)))
        self.decoder_films = nn.ModuleList(TimeFiLM(time_channels, c) for c in reversed(channels[:-1]))

    def forward(self, features, time):
        if len(features) != len(self.encoder_films):
            raise ValueError('Frontend pyramid depth does not match backbone')
        if time.ndim == 4:
            time = time.mean(dim=(-2, -1))
        if time.ndim != 2 or time.shape[1] != self.spec['time_channels']:
            raise ValueError('Time encoding incompatible with backbone')
        skips = [film(x, time) for film, x in zip(self.encoder_films, features)]
        x = self.bottleneck_film(self.bottleneck_attention(self.bottleneck(skips[-1])), time)
        for up, film, skip in zip(self.ups, self.decoder_films, reversed(skips[:-1])):
            x = film(up(x, skip), time)
        return x


class Stage1Model(nn.Module):
    def __init__(self, gfs_channels=25, terrain_channels=8, latlon_channels=2,
                 time_channels=6, out_channels=1, channels=(64,128,256,512),
                 attention_heads=8, attention_window=8, dropout=0.0,
                 branch_channels=(32,64,128,256)):
        super().__init__()
        self.stage = 1
        # GFS T2m / remaining 24 GFS predictors / static terrain+position.
        # Stage 1 has no station-observation branch and never receives observations.
        self.frontend = ThreeBranchFrontend(gfs_channels, terrain_channels+latlon_channels,
                                            channels, branch_channels, dropout)
        self.backbone = SharedBackbone(channels, time_channels, attention_heads, attention_window, dropout)
        self.head = nn.Sequential(ConvGNAct(channels[0], channels[0], dropout=dropout),
                                  nn.Conv2d(channels[0], out_channels, 1))

    def forward(self, gfs, terrain, latlon, time_features):
        return self.head(self.backbone(self.frontend(gfs, terrain, latlon), time_features))


class Stage2Model(Stage1Model):
    def __init__(self, gfs_channels=9, terrain_channels=8, latlon_channels=2,
                 time_channels=6, out_channels=1, channels=(64,128,256,512),
                 branch_channels=(32,64,128,256), attention_heads=8, attention_window=8, dropout=0.0):
        super().__init__(gfs_channels, terrain_channels, latlon_channels, time_channels,
                         out_channels, channels, attention_heads, attention_window, dropout,
                         branch_channels)
        self.stage = 2
        self.frontend = ThreeBranchFrontend(gfs_channels, terrain_channels+latlon_channels,
                                            channels, branch_channels, dropout)


def unwrap(model):
    while hasattr(model, '_orig_mod') or isinstance(model, nn.parallel.DistributedDataParallel):
        model = model._orig_mod if hasattr(model, '_orig_mod') else model.module
    return model


def canonical_state(state):
    result = {}
    for key, value in state.items():
        while key.startswith(('module.', '_orig_mod.')):
            key = key.split('.', 1)[1]
        result[key] = value
    return result


def transfer_backbone(model, checkpoint):
    """Strict transfer: only backbone tensors, never frontend/head/optimizer state."""
    ckpt = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
    model = unwrap(model)
    if ckpt.get('tandem_stage') != 1:
        raise ValueError('Transfer requires a TandemDA stage-1 checkpoint')
    if ckpt.get('backbone_spec') != model.backbone.spec:
        raise ValueError(f"Backbone specification mismatch: {ckpt.get('backbone_spec')} != {model.backbone.spec}")
    source = canonical_state(ckpt['model'])
    state = {k[len('backbone.'):]: v for k, v in source.items() if k.startswith('backbone.')}
    model.backbone.load_state_dict(state, strict=True)
    return {'source': str(Path(checkpoint).resolve()), 'tensors': len(state),
            'parameters': sum(p.numel() for p in model.backbone.parameters()), 'spec': model.backbone.spec}
