"""Stage 2 CPU experiment; independent smoke option; never reads official test set."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from src.data.cifar10 import load_train_val, split_summary
from src.models.vae import CNNVAE
from src.training.trainer import run_epoch
from src.training.evaluation import evaluate
from src.utils.seed import set_seed
from src.utils.visualization import plot_history, save_examples


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def save_checkpoint(path, model, optimizer, cfg, epoch, metrics, best, loader_generator):
    payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=cfg,
                   epoch=epoch, metrics=metrics, best_validation_total=best,
                   torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                   python_rng=random.getstate(), loader_rng=loader_generator.get_state())
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/vae_formal.json')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    cfg.setdefault('validation_seed', 43)
    cfg.setdefault('prior_seed', 44)
    cfg.setdefault('budget_seconds', 7200)
    if cfg['device'] != 'cpu' or cfg['beta'] != 1:
        raise ValueError('This approved experiment uses CPU and beta=1')
    expected = (45000, 5000, 100)
    actual = (cfg['train_size'], cfg['val_size'], cfg['epochs'])
    if args.smoke:
        if not (1 <= actual[0] <= 2048 and 1 <= actual[1] <= 1024 and 1 <= actual[2] <= 3):
            raise ValueError('Smoke limits exceeded')
    elif actual != expected:
        raise ValueError('Formal run requires 45000/5000 and 100 epochs')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'checkpoints').mkdir()
    started = time.perf_counter()
    deadline = started + cfg['budget_seconds'] - 30
    set_seed(cfg['seed'])
    torch.set_num_threads(cfg['threads'])
    cfg.update(data_root=str(Path(args.data_root).resolve()),
               command=subprocess.list2cmdline([sys.executable, *sys.argv]),
               purpose='stage2 regression smoke' if args.smoke else 'stage2 formal CNN-VAE',
               start_utc=datetime.now(timezone.utc).isoformat(),
               test_set_used=False, validation_estimator='one fixed-seed posterior sample per image; constant-free negative ELBO',
               selection_metric='validation_total (sampled posterior)',
               mean_reconstruction='0.5 * pixel SSE at z=mu; diagnostic only; not ELBO',
               active_unit_definition='population Var_validation(mu_j) > 0.01')
    write_json(out / 'config.json', cfg)
    source_paths = ['src/models/vae.py', 'src/losses/vae_loss.py', 'src/data/cifar10.py',
                    'src/training/trainer.py', 'src/training/evaluation.py', 'src/utils/seed.py',
                    'src/utils/visualization.py', 'scripts/train_vae_formal.py', args.config]
    write_json(out / 'environment.json', dict(
        python=sys.version, executable=sys.executable, platform=platform.platform(),
        torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
        matplotlib=matplotlib.__version__, cuda_available=torch.cuda.is_available(),
        cuda_build=torch.version.cuda, device=cfg['device'], threads=torch.get_num_threads(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        disk_free_bytes=shutil.disk_usage(out.resolve()).free,
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--porcelain=v1'], text=True),
        source_sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_paths}))
    train, val = load_train_val(args.data_root, cfg['seed'])
    write_json(out / 'data_split.json', split_summary(train, val, cfg['seed']))
    if args.smoke:
        train, val = Subset(train, range(cfg['train_size'])), Subset(val, range(cfg['val_size']))
    loader_generator = torch.Generator().manual_seed(cfg['seed'])
    train_loader = DataLoader(train, batch_size=cfg['batch_size'], shuffle=True,
                              generator=loader_generator, num_workers=cfg['num_workers'])
    val_loader = DataLoader(val, batch_size=cfg['batch_size'], shuffle=False,
                            generator=torch.Generator().manual_seed(1000), num_workers=cfg['num_workers'])
    model = CNNVAE(cfg['latent_dim'], cfg['hidden_dim']).to(cfg['device'])
    (out / 'model.txt').write_text(str(model) + '\nparameters=' + str(sum(p.numel() for p in model.parameters())), encoding='utf-8')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    best, best_epoch, completed, reason = float('inf'), 0, 0, 'completed'
    rows = []
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as stream, (out / 'train.log').open('w', encoding='utf-8') as log:
        writer = None
        for epoch in range(1, cfg['epochs'] + 1):
            if rows and time.perf_counter() + max(r['seconds'] for r in rows[-5:]) + 30 >= deadline:
                reason = 'budget_stop_before_next_epoch'
                break
            tick = time.perf_counter()
            try:
                tr = run_epoch(model, train_loader, cfg['device'], cfg['beta'], optimizer, deadline=deadline)
                va, dimensions = evaluate(model, val_loader, cfg['device'], cfg['validation_seed'], cfg['beta'], deadline=deadline)
            except TimeoutError as error:
                # final.pt retains the last fully validated epoch; interrupted weights are distinct.
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=cfg,
                                epoch_in_progress=epoch, error=str(error)), out / 'checkpoints' / 'interrupted.pt')
                reason = 'deadline_interrupted_epoch'
                break
            row = dict(epoch=epoch, global_step=epoch * len(train_loader), learning_rate=cfg['learning_rate'], seconds=time.perf_counter()-tick)
            row.update({f'train_{k}': v for k, v in tr.items()})
            row.update({f'validation_{k}': v for k, v in va.items()})
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
            completed = epoch
            if va['total'] < best:
                best, best_epoch = va['total'], epoch
                save_checkpoint(out / 'checkpoints' / 'best.pt', model, optimizer, cfg, epoch, row, best, loader_generator)
            save_checkpoint(out / 'checkpoints' / 'final.pt', model, optimizer, cfg, epoch, row, best, loader_generator)
            if epoch == 1:
                write_json(out / 'feasibility.json', dict(first_epoch_seconds=row['seconds'],
                    projected_100_epoch_seconds=row['seconds'] * 100,
                    remaining_budget_seconds=deadline - time.perf_counter(),
                    note='Projection only; includes train and dual validation, excludes checkpoint/figures overhead.'))
            if epoch == 1 or epoch % 10 == 0:
                save_examples(model, val, out / 'samples' / f'epoch-{epoch:03d}', cfg['prior_seed'], cfg['sample_count'])
        if not completed:
            raise RuntimeError('No fully validated epoch completed')
    # Reload each artifact explicitly; figures and latent summaries belong to that checkpoint.
    summaries = {}
    for name in ['best', 'final']:
        checkpoint_path = out / 'checkpoints' / f'{name}.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model'])
        metrics, dimensions = evaluate(model, val_loader, cfg['device'], cfg['validation_seed'], cfg['beta'])
        write_json(out / f'{name}_validation.json', dict(epoch=checkpoint['epoch'], metrics=metrics, dimensions=dimensions))
        with (out / f'{name}_latent_dimensions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['dimension', *dimensions.keys()])
            writer.writerows([i, *[values[i] for values in dimensions.values()]] for i in range(cfg['latent_dim']))
        save_examples(model, val, out / 'samples' / name, cfg['prior_seed'], cfg['sample_count'])
        summaries[name] = dict(epoch=checkpoint['epoch'], metrics=metrics,
                               checkpoint_bytes=checkpoint_path.stat().st_size,
                               checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())
    plot_history(out / 'metrics.csv', out / 'figures')
    write_json(out / 'summary.json', dict(status=reason, completed_epochs=completed,
        best_epoch=best_epoch, best_validation_total=best, wall_seconds=time.perf_counter()-started,
        optimizer_steps=completed * len(train_loader), test_set_used=False, checkpoints=summaries))
    print(json.dumps(dict(status=reason, completed_epochs=completed, best_epoch=best_epoch,
                          wall_seconds=time.perf_counter()-started)), flush=True)


if __name__ == '__main__':
    main()
