"""Stage-1 only: bounded smoke training. No official test-set access."""
import argparse
import csv
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image
from src.data.cifar10 import load_train_val, split_summary
from src.models.vae import CNNVAE
from src.training.trainer import run_epoch
from src.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/vae_smoke.json')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', default='outputs/stage1-smoke')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if not (1 <= cfg['epochs'] <= 3 and 1 <= cfg['train_size'] <= 2048
            and 1 <= cfg['val_size'] <= 1024):
        raise ValueError('Stage 1 budget: <=3 epochs, <=2048 train, <=1024 validation')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite a previous run.
    started = time.perf_counter()
    set_seed(cfg['seed'])
    torch.set_num_threads(cfg['threads'])
    cfg.update(data_root=str(Path(args.data_root).resolve()),
               train_reconstruction='sampled posterior (reparameterization)',
               validation_reconstruction='deterministic posterior mean',
               test_set_used=False, command=subprocess.list2cmdline([sys.executable, *sys.argv]),
               purpose='stage1 correctness smoke; not formal performance')
    (out / 'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    environment = {
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'torch': torch.__version__, 'torchvision': torchvision.__version__, 'numpy': np.__version__,
        'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
        'cudnn': torch.backends.cudnn.version(), 'device': cfg['device'],
        'threads': torch.get_num_threads(), 'disk_free_bytes': shutil.disk_usage(out.resolve()).free,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable; see host_environment.txt',
    }
    (out / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    train, val = load_train_val(args.data_root, cfg['seed'], args.download)
    summary = split_summary(train, val, cfg['seed'])
    (out / 'data_split.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    # Full split is already shuffled with fixed seed; use only train/validation prefixes.
    train_small = Subset(train, range(cfg['train_size']))
    val_small = Subset(val, range(cfg['val_size']))
    def class_counts(subset, size):
        return np.bincount(np.asarray(subset.dataset.targets)[subset.indices[:size]], minlength=10).tolist()
    summary['smoke_train_class_counts'] = class_counts(train, cfg['train_size'])
    summary['smoke_validation_class_counts'] = class_counts(val, cfg['val_size'])
    (out / 'data_split.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    generator = torch.Generator().manual_seed(cfg['seed'])
    train_loader = DataLoader(train_small, batch_size=cfg['batch_size'], shuffle=True,
                              generator=generator, num_workers=cfg['num_workers'])
    val_loader = DataLoader(val_small, batch_size=cfg['batch_size'], shuffle=False,
                            num_workers=cfg['num_workers'])
    model = CNNVAE(cfg['latent_dim'], cfg['hidden_dim']).to(cfg['device'])
    (out / 'model.txt').write_text(str(model) + '\nparameters=' + str(sum(p.numel() for p in model.parameters())), encoding='utf-8')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    fields = ['epoch', 'global_step', 'learning_rate', 'seconds'] + [
        f'{split}_{name}' for split in ['train', 'validation'] for name in ['total', 'reconstruction', 'kl']]
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as metrics, (out / 'train.log').open('w', encoding='utf-8') as log:
        writer = csv.DictWriter(metrics, fieldnames=fields)
        writer.writeheader()
        log.write('train=sampled posterior; validation=posterior mean; per-image sums then batch mean\n')
        for epoch in range(1, cfg['epochs'] + 1):
            tick = time.perf_counter()
            tr = run_epoch(model, train_loader, cfg['device'], cfg['beta'], optimizer)
            va = run_epoch(model, val_loader, cfg['device'], cfg['beta'])
            row = dict(epoch=epoch, global_step=epoch * len(train_loader), learning_rate=cfg['learning_rate'], seconds=time.perf_counter()-tick)
            row.update({f'train_{k}': v for k, v in tr.items()})
            row.update({f'validation_{k}': v for k, v in va.items()})
            writer.writerow(row)
            metrics.flush()
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
    (out / 'samples').mkdir()
    model.eval()
    sample_generator = torch.Generator(device=cfg['device']).manual_seed(cfg['seed'] + 1)
    samples = model.sample_prior(cfg['sample_count'], generator=sample_generator)
    save_image(samples.cpu(), out / 'samples' / 'prior_grid.png', nrow=8)
    (out / 'checkpoints').mkdir()
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'config': cfg,
                'epoch': cfg['epochs'], 'purpose': 'smoke only'}, out / 'checkpoints' / 'last.pt')
    result = dict(wall_seconds=time.perf_counter()-started, optimizer_steps=cfg['epochs']*len(train_loader),
                  sample_shape=list(samples.shape), sample_range=[samples.min().item(), samples.max().item()],
                  checkpoint_bytes=(out / 'checkpoints' / 'last.pt').stat().st_size)
    (out / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
