import csv
import json
from pathlib import Path
import time

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.losses.vae_loss import vae_loss
from src.models.vae import CNNVAE
from src.training.evaluation import evaluate
from src.training.trainer import run_epoch


def test_validation_fixed_noise_weighting_and_rng_isolation():
    model = CNNVAE()
    x = torch.rand(3, 3, 32, 32)
    loader = DataLoader(TensorDataset(x, torch.zeros(3)), batch_size=2,
                        generator=torch.Generator().manual_seed(1000))
    before = torch.get_rng_state().clone()
    metrics, dimensions = evaluate(model, loader, seed=43)
    assert torch.equal(torch.get_rng_state(), before)
    repeated, repeated_dimensions = evaluate(model, loader, seed=43)
    assert metrics == repeated and dimensions == repeated_dimensions
    changed, _ = evaluate(model, loader, seed=44)
    assert metrics['reconstruction'] != changed['reconstruction']
    assert not model.training
    generator = torch.Generator().manual_seed(43)
    expected = dict.fromkeys(['total', 'reconstruction', 'kl', 'mean_reconstruction'], 0.0)
    with torch.no_grad():
        for batch in [x[:2], x[2:]]:
            mu, logvar = model.encode(batch)
            z = mu + (0.5 * logvar).exp() * torch.randn(mu.shape, generator=generator)
            losses = vae_loss(batch, model.decode(z), mu, logvar)
            losses['mean_reconstruction'] = vae_loss(batch, model.decode(mu), mu, logvar)['reconstruction']
            for name in expected:
                expected[name] += losses[name].item() * len(batch) / 3
    for name in expected:
        assert metrics[name] == pytest.approx(expected[name], abs=1e-6)
    assert sum(dimensions['mean_kl']) == pytest.approx(metrics['kl'], abs=1e-5)
    assert metrics['active_units'] == sum(v > 0.01 for v in dimensions['variance_mu'])
    assert all(len(values) == 128 for values in dimensions.values())


def test_validation_statistics_have_known_reference():
    class ReferenceModel(torch.nn.Module):
        def encode(self, x):
            return x[:, :2], torch.zeros_like(x[:, :2])

        def decode(self, z):
            return z

    x = torch.tensor([[0., 0.], [2., 0.], [4., 0.]])
    metrics, dimensions = evaluate(ReferenceModel(), [(x, None)])
    assert dimensions['mean_mu'] == [2., 0.]
    assert dimensions['variance_mu'] == pytest.approx([8 / 3, 0])
    assert dimensions['mean_posterior_variance'] == [1., 1.]
    assert dimensions['mean_kl'] == pytest.approx([10 / 3, 0])
    assert metrics['active_units'] == 1
    assert metrics['mean_reconstruction'] == 0


def test_deadline_and_empty_loader():
    model = CNNVAE()
    loader = [(torch.rand(1, 3, 32, 32), None)]
    with pytest.raises(TimeoutError):
        evaluate(model, loader, deadline=time.perf_counter() - 1)
    with pytest.raises(TimeoutError):
        run_epoch(model, loader, 'cpu', deadline=time.perf_counter() - 1)
    with pytest.raises(ValueError, match='Empty'):
        evaluate(model, [])


def test_formal_smoke_artifacts(request):
    # Enable only after a real-data smoke through the complete formal entry point.
    output = request.config.getoption('--formal-smoke-output')
    if not output:
        pytest.skip('No formal-entry smoke artifacts supplied')
    output = Path(output)
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    with (output / 'metrics.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == summary['completed_epochs'] == 2
    best = min(rows, key=lambda r: float(r['validation_total']))
    assert summary['best_epoch'] == int(best['epoch'])
    for name, row in [('best', best), ('final', rows[-1])]:
        checkpoint = torch.load(output / 'checkpoints' / f'{name}.pt', weights_only=False)
        evaluation = json.loads((output / f'{name}_validation.json').read_text(encoding='utf-8'))
        assert checkpoint['epoch'] == int(row['epoch']) == evaluation['epoch']
        assert checkpoint['metrics']['validation_total'] == pytest.approx(float(row['validation_total']))
        assert evaluation['metrics']['total'] == pytest.approx(float(row['validation_total']), abs=1e-6)
        assert set(['optimizer', 'torch_rng', 'numpy_rng', 'python_rng', 'loader_rng']).issubset(checkpoint)
        assert (output / 'samples' / name / 'prior_grid.png').is_file()
        assert (output / 'samples' / name / 'reconstruction_grid.png').is_file()
    assert (output / 'figures' / 'training_curves.png').is_file()
    assert summary['test_set_used'] is False
