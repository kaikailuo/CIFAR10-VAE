import torch
from torch import nn


class CNNVAE(nn.Module):
    def __init__(self, latent_dim=128, hidden_dim=512):
        super().__init__()
        self.latent_dim = latent_dim
        channels = [3, 32, 64, 128, 256]
        blocks = []
        for cin, cout in zip(channels[:-1], channels[1:]):
            blocks.extend([nn.Conv2d(cin, cout, 4, 2, 1), nn.ReLU()])
        self.encoder = nn.Sequential(*blocks)
        self.hidden = nn.Sequential(nn.Flatten(), nn.Linear(1024, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.project = nn.Linear(latent_dim, 1024)
        blocks = []
        channels = [256, 128, 64, 32, 3]
        for i, (cin, cout) in enumerate(zip(channels[:-1], channels[1:])):
            blocks.extend([nn.ConvTranspose2d(cin, cout, 4, 2, 1),
                           nn.Sigmoid() if i == 3 else nn.ReLU()])
        self.decoder = nn.Sequential(*blocks)

    def encode(self, x):
        features = self.hidden(self.encoder(x))
        return self.mu(features), self.logvar(features)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z):
        return self.decoder(self.project(z).reshape(-1, 256, 2, 2))

    def forward(self, x, sample=None):
        # Training samples q(z|x); eval defaults to deterministic posterior mean.
        mu, logvar = self.encode(x)
        sample = self.training if sample is None else sample
        z = self.reparameterize(mu, logvar) if sample else mu
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def sample_prior(self, count, generator=None):
        if self.training:
            raise RuntimeError('Call eval() before prior sampling')
        device = next(self.parameters()).device
        z = torch.randn(count, self.latent_dim, device=device, generator=generator)
        return self.decode(z)
