import torch
import time
from src.losses.vae_loss import vae_loss


def run_epoch(model, loader, device, beta=1.0, optimizer=None, deadline=None):
    training = optimizer is not None
    model.train(training)
    totals = dict.fromkeys(['total', 'reconstruction', 'kl'], 0.0)
    count = 0
    with torch.set_grad_enabled(training):
        for x, _labels in loader:  # Labels are deliberately never passed to the model.
            if deadline is not None and time.perf_counter() >= deadline:
                raise TimeoutError('Training reached run deadline')
            x = x.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(x, sample=training)
            losses = vae_loss(x, reconstruction, mu, logvar, beta)
            if not all(torch.isfinite(v).item() for v in losses.values()):
                raise FloatingPointError('Non-finite loss')
            if training:
                losses['total'].backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all().item()
                           for p in model.parameters() if p.requires_grad):
                    raise FloatingPointError('Missing or non-finite gradient')
                optimizer.step()
            for name in totals:
                totals[name] += losses[name].item() * len(x)
            count += len(x)
    if count == 0:
        raise ValueError('Empty loader')
    return {name: value / count for name, value in totals.items()}
