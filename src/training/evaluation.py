"""Validation only: fixed-noise Monte Carlo ELBO and posterior diagnostics."""
import time

import torch
from src.losses.vae_loss import vae_loss


@torch.no_grad()
def evaluate(model, loader, device='cpu', seed=43, beta=1.0, deadline=None):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = dict.fromkeys(['total', 'reconstruction', 'kl', 'mean_reconstruction'], 0.0)
    mus, logvars = [], []
    count = 0
    for x, _labels in loader:
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError('Validation reached run deadline')
        x = x.to(device)
        mu, logvar = model.encode(x)
        eps = torch.randn(mu.shape, device=device, generator=generator)
        sampled = model.decode(mu + (0.5 * logvar).exp() * eps)
        losses = vae_loss(x, sampled, mu, logvar, beta)
        losses['mean_reconstruction'] = vae_loss(x, model.decode(mu), mu, logvar, beta)['reconstruction']
        if not all(torch.isfinite(value).item() for value in losses.values()):
            raise FloatingPointError('Non-finite validation loss')
        for name in totals:
            totals[name] += losses[name].item() * len(x)
        count += len(x)
        mus.append(mu.cpu().double())
        logvars.append(logvar.cpu().double())
    if not count:
        raise ValueError('Empty validation loader')
    mu, logvar = torch.cat(mus), torch.cat(logvars)
    variance_mu = mu.var(0, unbiased=False)
    mean_variance = logvar.exp().mean(0)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean(0)
    dimensions = {
        'mean_mu': mu.mean(0).tolist(), 'variance_mu': variance_mu.tolist(),
        'mean_posterior_variance': mean_variance.tolist(), 'mean_kl': kl.tolist(),
        'aggregate_variance': (variance_mu + mean_variance).tolist(),
    }
    metrics = {name: value / count for name, value in totals.items()}
    metrics.update(active_units=int((variance_mu > 0.01).sum()),
                   kl_dimensions_gt_0_01=int((kl > 0.01).sum()),
                   mean_posterior_variance=mean_variance.mean().item(),
                   mean_variance_mu=variance_mu.mean().item())
    return metrics, dimensions
