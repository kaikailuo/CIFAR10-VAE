def vae_loss(x, reconstruction, mu, logvar, beta=1.0):
    """Unit-variance Gaussian NLL (without constant) + KL; mean over images."""
    recon = 0.5 * (x - reconstruction).square().flatten(1).sum(1)
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1)
    return {'total': (recon + beta * kl).mean(),
            'reconstruction': recon.mean(), 'kl': kl.mean()}
