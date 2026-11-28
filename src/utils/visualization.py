"""Offline figures; no model selection or test data access."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image


@torch.no_grad()
def save_examples(model, validation, directory, seed=44, count=64):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    save_image(model.sample_prior(count, generator=generator).cpu(), directory / 'prior_grid.png', nrow=8)
    originals = torch.stack([validation[i][0] for i in range(min(32, len(validation)))]).to(device)
    mu, logvar = model.encode(originals)
    eps = torch.randn(mu.shape, device=device, generator=torch.Generator(device=device).manual_seed(seed + 1))
    # Each block: 8 originals, 8 posterior-mean reconstructions, 8 sampled reconstructions.
    mean, sampled = model.decode(mu), model.decode(mu + (0.5 * logvar).exp() * eps)
    blocks = [torch.cat([originals[i:i+8], mean[i:i+8], sampled[i:i+8]]) for i in range(0, len(originals), 8)]
    save_image(torch.cat(blocks).cpu(), directory / 'reconstruction_grid.png', nrow=8)


def plot_history(csv_path, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(r['epoch']) for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for ax, metric in zip(axes.flat[:3], ['total', 'reconstruction', 'kl']):
        for split, label in [('train', 'Train: posterior sample'), ('validation', 'Validation: fixed posterior sample')]:
            ax.plot(epochs, [float(r[f'{split}_{metric}']) for r in rows], label=label)
        if metric == 'reconstruction':
            ax.plot(epochs, [float(r['validation_mean_reconstruction']) for r in rows], label='Validation: posterior mean', linestyle='--')
        ax.set(xlabel='Epoch', ylabel='Nats per image (constant omitted)', title=metric.capitalize())
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    ax = axes.flat[3]
    ax.plot(epochs, [int(r['validation_active_units']) for r in rows], label='Var(mu) > 0.01')
    ax.plot(epochs, [int(r['validation_kl_dimensions_gt_0_01']) for r in rows], label='Mean KL per dim > 0.01')
    ax.set(xlabel='Epoch', ylabel='Dimensions', title='Latent utilization', ylim=(0, 128))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle('CNN-VAE: unit-variance Gaussian objective, beta=1')
    fig.savefig(directory / 'training_curves.png', dpi=160)
    plt.close(fig)
