"""Audit saved run artifacts and plot latent statistics; no dataset access."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import torch


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def analyze(directory):
    out = Path(directory)
    cfg, summary = read_json(out / 'config.json'), read_json(out / 'summary.json')
    environment = read_json(out / 'environment.json')
    with (out / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert summary['status'] == 'completed'
    assert len(rows) == cfg['epochs'] == summary['completed_epochs']
    assert [int(row['epoch']) for row in rows] == list(range(1, cfg['epochs'] + 1))
    batches = math.ceil(cfg['train_size'] / cfg['batch_size'])
    for row in rows:
        assert all(math.isfinite(float(value)) for value in row.values())
        assert int(row['global_step']) == int(row['epoch']) * batches
        assert float(row['learning_rate']) == cfg['learning_rate']
        for split in ['train', 'validation']:
            assert math.isclose(float(row[f'{split}_total']),
                                float(row[f'{split}_reconstruction']) + float(row[f'{split}_kl']), abs_tol=2e-5)
    best = min(rows, key=lambda row: float(row['validation_total']))
    assert int(best['epoch']) == summary['best_epoch']
    assert summary['optimizer_steps'] == batches * cfg['epochs']
    assert summary['wall_seconds'] < cfg['budget_seconds']
    assert summary['test_set_used'] is False and cfg['test_set_used'] is False
    for source, expected in environment['source_sha256'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == expected, source
    diagnostics = {}
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), layout='constrained')
    for column, name in enumerate(['best', 'final']):
        row = best if name == 'best' else rows[-1]
        checkpoint_path = out / 'checkpoints' / f'{name}.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        reference = summary['checkpoints'][name]
        assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == reference['checkpoint_sha256']
        assert checkpoint['epoch'] == reference['epoch'] == int(row['epoch'])
        assert all(torch.isfinite(value).all().item() for value in checkpoint['model'].values())
        evaluation = read_json(out / f'{name}_validation.json')
        assert evaluation['epoch'] == checkpoint['epoch']
        for key, value in evaluation['metrics'].items():
            assert math.isclose(value, float(row[f'validation_{key}']), abs_tol=1e-6)
        dimensions = evaluation['dimensions']
        with (out / f'{name}_latent_dimensions.csv').open(encoding='utf-8', newline='') as stream:
            dimension_rows = list(csv.DictReader(stream))
        assert len(dimension_rows) == cfg['latent_dim']
        for index, dimension_row in enumerate(dimension_rows):
            assert int(dimension_row['dimension']) == index
            assert all(float(dimension_row[key]) == values[index] for key, values in dimensions.items())
        kl = dimensions['mean_kl']
        variance_mu = dimensions['variance_mu']
        assert all(len(values) == cfg['latent_dim'] for values in dimensions.values())
        assert math.isclose(sum(kl), evaluation['metrics']['kl'], abs_tol=1e-5)
        assert sum(v > 0.01 for v in variance_mu) == evaluation['metrics']['active_units']
        for mu_variance, posterior_variance, aggregate in zip(
                variance_mu, dimensions['mean_posterior_variance'], dimensions['aggregate_variance']):
            assert math.isclose(mu_variance + posterior_variance, aggregate, abs_tol=1e-12)
        diagnostics[name] = dict(epoch=checkpoint['epoch'],
            active_units=evaluation['metrics']['active_units'],
            kl_dimensions_gt_0_01=sum(v > 0.01 for v in kl),
            kl_dimensions_gt_0_1=sum(v > 0.1 for v in kl),
            kl_dimensions_gt_1=sum(v > 1 for v in kl),
            top5_kl_fraction=sum(sorted(kl, reverse=True)[:5]) / sum(kl),
            top10_kl_fraction=sum(sorted(kl, reverse=True)[:10]) / sum(kl),
            mean_aggregate_variance=sum(dimensions['aggregate_variance']) / cfg['latent_dim'])
        for ax, values, title in zip(axes[:, column],
                [kl, variance_mu, dimensions['mean_posterior_variance']],
                ['Mean KL (nats)', 'Population Var(mu)', 'Mean posterior variance']):
            ax.bar(range(cfg['latent_dim']), values, width=1, color='#246b9c')
            ax.set(xlabel='Latent dimension (original order)', ylabel=title,
                   title=f'{name.capitalize()} checkpoint, epoch {checkpoint["epoch"]}')
            ax.grid(axis='y', alpha=0.2)
        axes[1, column].axhline(0.01, color='#cc6323', linestyle='--', label='Active threshold 0.01')
        axes[1, column].legend(fontsize=8)
        axes[2, column].axhline(1, color='#cc6323', linestyle='--', label='Prior variance 1')
        axes[2, column].legend(fontsize=8)
    for name in ['best', 'final']:
        for filename in ['prior_grid.png', 'reconstruction_grid.png']:
            assert (out / 'samples' / name / filename).is_file()
    assert (out / 'figures' / 'training_curves.png').is_file()
    pngs = list(out.rglob('*.png'))
    for path in pngs:
        with Image.open(path) as image:
            image.verify()
    (out / 'figures').mkdir(exist_ok=True)
    fig.suptitle('Validation latent diagnostics: 128-dimensional CNN-VAE')
    fig.savefig(out / 'figures' / 'latent_statistics.png', dpi=160)
    plt.close(fig)
    result = dict(verified=True, completed_epochs=len(rows), optimizer_steps=summary['optimizer_steps'],
                  best_epoch=summary['best_epoch'], finite_metrics=True, source_hashes_match=True,
                  checkpoint_hashes_match=True, test_set_used=False,
                  png_count=len(list(out.rglob('*.png'))), latent_diagnostics=diagnostics)
    (out / 'artifact_verification.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    analyze(parser.parse_args().output)
