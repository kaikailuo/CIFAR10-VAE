import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from src.data.cifar10 import load_train_val, load_test, stratified_split, split_summary
from src.losses.vae_loss import vae_loss
from src.models.vae import CNNVAE
from src.training.trainer import run_epoch


def test_real_data_split_and_batch(request):
    root = request.config.getoption('--data-root')
    train, val = load_train_val(root)
    test = load_test(root)  # Integrity only; never fed to model or optimizer.
    assert (len(train), len(val), len(test)) == (45000, 5000, 10000)
    assert set(train.indices).isdisjoint(val.indices)
    assert set(train.indices) | set(val.indices) == set(range(50000))
    targets = np.array(train.dataset.targets)
    assert np.bincount(targets[train.indices]).tolist() == [4500] * 10
    assert np.bincount(targets[val.indices]).tolist() == [500] * 10
    assert np.bincount(test.targets).tolist() == [1000] * 10
    again, _ = stratified_split(targets, 42)
    other, _ = stratified_split(targets, 43)
    assert np.array_equal(again, train.indices)
    assert not np.array_equal(other, again)
    x, y = next(iter(DataLoader(train, batch_size=128)))
    assert x.shape == (128, 3, 32, 32) and y.shape == (128,)
    assert x.dtype == torch.float32 and 0 <= x.min() <= x.max() <= 1
    # torchvision data integrity checks MD5; inspect raw train/val pixels, not test images.
    assert train.dataset.data.min() == 0 and train.dataset.data.max() == 255
    evidence = split_summary(train, val)
    evidence.update(test_count=len(test), test_class_counts=np.bincount(test.targets).tolist(),
                    batch_shape=list(x.shape), batch_range=[x.min().item(), x.max().item()],
                    test_usage='counts/labels/integrity only; no evaluation or tuning')
    print('\nDATA_EVIDENCE=' + json.dumps(evidence))


def test_encoder_and_actual_spatial_shapes():
    model = CNNVAE()
    x = torch.rand(2, 3, 32, 32)
    sizes = []
    for layer in model.encoder:
        x = layer(x)
        if isinstance(layer, torch.nn.Conv2d):
            sizes.append(list(x.shape))
    assert sizes == [[2, 32, 16, 16], [2, 64, 8, 8], [2, 128, 4, 4], [2, 256, 2, 2]]
    mu, logvar = model.encode(torch.rand(2, 3, 32, 32))
    assert mu.shape == logvar.shape == (2, 128)
    print('\nENCODER_SHAPES=' + json.dumps(sizes))


def test_decoder_shapes_and_range():
    model = CNNVAE().eval()
    z = torch.randn(2, 128)
    x = model.project(z).reshape(2, 256, 2, 2)
    sizes = []
    for layer in model.decoder:
        x = layer(x)
        if isinstance(layer, torch.nn.ConvTranspose2d):
            sizes.append(list(x.shape))
    assert sizes == [[2, 128, 4, 4], [2, 64, 8, 8], [2, 32, 16, 16], [2, 3, 32, 32]]
    assert torch.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1
    print('\nDECODER_SHAPES=' + json.dumps(sizes))


def test_loss_exact_reduction_and_finite():
    x, recon = torch.ones(2, 3, 32, 32), torch.zeros(2, 3, 32, 32)
    mu, logvar = torch.ones(2, 128), torch.zeros(2, 128)
    losses = vae_loss(x, recon, mu, logvar, beta=0.5)
    assert losses['reconstruction'].item() == 1536
    assert losses['kl'].item() == 64
    assert losses['total'].item() == 1568
    assert all(torch.isfinite(v) for v in losses.values())


def test_gradients_all_finite():
    model = CNNVAE().train()
    x = torch.rand(4, 3, 32, 32)
    losses = vae_loss(x, *model(x))
    assert all(torch.isfinite(v) for v in losses.values())
    losses['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.mu.weight.grad.abs().sum() > 0
    assert model.logvar.weight.grad.abs().sum() > 0


def test_prior_generation(tmp_path):
    model = CNNVAE().eval()
    x = model.sample_prior(16)
    assert x.shape == (16, 3, 32, 32)
    assert torch.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1
    path = tmp_path / 'prior.png'
    save_image(x, path, nrow=4)
    assert path.stat().st_size > 0


def test_one_update_changes_parameters_and_loss():
    model = CNNVAE()
    x = torch.rand(8, 3, 32, 32)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    model.eval()
    with torch.no_grad():
        loss_before = vae_loss(x, *model(x))['total'].item()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = run_epoch(model, [(x, torch.zeros(8))], 'cpu', optimizer=optimizer)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())
    run_epoch(model, [(x, torch.zeros(8))], 'cpu')
    assert not model.training
    with torch.no_grad():
        loss_after = vae_loss(x, *model(x))['total'].item()
    assert np.isfinite(loss_after) and loss_before != loss_after
    print(f'\nUPDATE_EVIDENCE: posterior_mean_loss_before={loss_before}, after={loss_after}')


def test_reparameterization_and_mode():
    model = CNNVAE()
    x = torch.rand(2, 3, 32, 32)
    mu, logvar = torch.zeros(2048, 128), torch.zeros(2048, 128)
    samples = model.reparameterize(mu, logvar)
    assert abs(samples.mean()) < 0.01 and abs(samples.var() - 1) < 0.02
    model.eval()
    assert torch.equal(model(x)[0], model(x)[0])
    model.train()
    assert not torch.equal(model(x)[0], model(x)[0])
    with pytest.raises(RuntimeError):
        model.sample_prior(2)
