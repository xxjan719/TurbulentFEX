"""Sample existing Stage-II checkpoints without truth-covariance matching.

Inference mirrors FN_Net in ODEParser.py and ResidualVAE in helper.py, using
state dictionaries directly so feedback does not import training/FAISS/plots.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class ModelAsset:
    kind: str
    directory: Path
    stats: Path | None = None

    @property
    def label(self):
        return f'{self.kind}: {self.directory.name}'


def discover_models(noise_dir):
    assets = []
    for parent in (noise_dir, noise_dir / 'deter1000'):
        for folder in sorted(parent.glob('second_stage_*_constant')):
            stats_dir = folder.with_name(folder.name.replace('_constant', '_independent'))
            for kind, filename, stats in (
                ('SRAN', 'Neural_Network.pth', 'data_inference.pt'),
                ('TFDM', 'Residual_Network.pth', 'data_inference_residual.pt'),
                ('VAE', 'ResidualVAE.pth', 'data_inference_vae.pt'),
            ):
                if (folder / filename).is_file() and (stats_dir / stats).is_file():
                    assets.append(ModelAsset(kind, folder, stats_dir / stats))
        for folder in sorted(parent.glob('second_stage_*')):
            if any(folder.glob('FN_dim1_t*.pth')):
                assets.append(ModelAsset('time-dependent single', folder))
            if any(folder.glob('FN_3to3_t*.pth')):
                assets.append(ModelAsset('time-dependent multi', folder))
    return assets


def sample_model(asset, count=100000, seed=1234, diff_scale=20.0, time_steps=None):
    import torch
    import torch.nn.functional as F

    rng = torch.Generator(device='cpu').manual_seed(seed)

    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True)

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32)

    def fn(weights, x):
        for key in ('input', 'fc1', 'fc2'):
            x = torch.tanh(F.linear(x, weights[key + '.weight'], weights[key + '.bias']))
        return F.linear(x, weights['output.weight'], weights['output.bias'])

    def sequential(weights, prefix, x, final):
        for index in range(0, final + 1, 2):
            key = f'{prefix}.{index}'
            x = F.linear(x, weights[key + '.weight'], weights[key + '.bias'])
            if index < final:
                x = torch.tanh(x)
        return x

    def normalize(x, stats, mean, std):
        sd = tensor(stats[std])
        if not torch.isfinite(sd).all() or (sd <= 0).any():
            raise ValueError(f'Invalid normalization standard deviation: {asset.stats}: {std}')
        return (x - tensor(stats[mean])) / sd

    def unscale(x, stats, mean, std, default):
        scale = float(stats.get('diff_scale', default))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('diff_scale must be finite and positive')
        return (x * tensor(stats[std]) + tensor(stats[mean])) / scale

    outputs = []
    with torch.no_grad():
        if asset.stats is not None:
            stats = load(asset.stats)
            filenames = {'SRAN': 'Neural_Network.pth', 'TFDM': 'Residual_Network.pth', 'VAE': 'ResidualVAE.pth'}
            weights = load(asset.directory / filenames[asset.kind])
            for start in range(0, count, 4096):
                n = min(4096, count - start)
                z = torch.randn(n, 3, generator=rng)
                if asset.kind == 'SRAN':
                    y = fn(weights, normalize(z, stats, 'ZT_mean', 'ZT_std'))
                    y = unscale(y, stats, 'ODE_mean', 'ODE_std', diff_scale)
                elif asset.kind == 'TFDM':
                    y = fn(weights, normalize(z, stats, 'U_mean', 'U_std'))
                    y = unscale(y, stats, 'RES_mean', 'RES_std', 1.0)
                else:
                    latent_dim = int(stats.get('latent_dim', 8))
                    latent = torch.randn(n, latent_dim, generator=rng)
                    if int(stats.get('vae_format', 1)) < 2:
                        encoded = sequential(weights, 'encoder', normalize(z, stats, 'ZT_mean', 'ZT_std'), 2)
                        mu = F.linear(encoded, weights['enc_mu.weight'], weights['enc_mu.bias'])
                        logvar = F.linear(encoded, weights['enc_logvar.weight'], weights['enc_logvar.bias'])
                        latent = mu + torch.exp(0.5 * logvar) * latent
                    y = sequential(weights, 'decoder', latent, 4)
                    y = unscale(y, stats, 'RES_mean', 'RES_std', diff_scale)
                outputs.append(y.numpy())
        else:
            # Require every time step and dimension: never fill missing models with zeros.
            if time_steps is None or time_steps < 1:
                raise ValueError('Time-dependent sampling requires the dataset time-step count')
            if count < time_steps:
                raise ValueError(f'Use --sample-count >= {time_steps} to cover every time step')
            multi = asset.kind == 'time-dependent multi'
            keys = ['3to3'] if multi else ['dim1', 'dim2', 'dim3']
            for step in range(time_steps):
                for key in keys:
                    for name in (f'FN_{key}_t{step}.pth', f'norm_params_{key}_t{step}.npy'):
                        if not (asset.directory / name).is_file():
                            raise FileNotFoundError(f'Missing time-dependent model asset: {asset.directory / name}')
            for step in range(time_steps):
                n = count // time_steps + (step < count % time_steps)
                z = torch.randn(n, 3, generator=rng)
                cols = []
                for index, key in enumerate(keys):
                    weights = load(asset.directory / f'FN_{key}_t{step}.pth')
                    # Existing repository normalization files are NumPy dictionaries.
                    stats = np.load(asset.directory / f'norm_params_{key}_t{step}.npy', allow_pickle=True).item()
                    x = z if multi else z[:, index:index + 1]
                    y = fn(weights, x) * tensor(stats['std']) + tensor(stats['mean'])
                    cols.append(y / diff_scale)
                outputs.append(torch.cat(cols, dim=1).numpy())
    samples = np.concatenate(outputs)
    if samples.shape != (count, 3) or not np.isfinite(samples).all():
        raise ValueError('Model generated invalid residual samples; feedback stopped')
    return samples
