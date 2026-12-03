"""Train VTC on one GPU.

Iterations 1..freeze_iter: the early MobileNetV3 layers are frozen (BatchNorm
statistics fixed); the last backbone stage is trained at lr_last_stage and the
projector and classifier at lr_head.
Iterations freeze_iter+1..total_iter: the whole network is trained with a new
Adam optimizer, lr_early_backbone for the early layers and lr_joint for all
other parameters.
Each phase follows a cosine schedule towards eta_min over its own period.

Usage:
    python train_vtc.py --config options/train_vtc.json
"""

import argparse
import glob
import json
import logging
import math
import os
import random
import re

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from data.datasets import TestDataset, TrainDataset
from data.normalize import Normalizer
from models.vtc import VTC


class Trainer:
    def __init__(self, config, device):
        self.cfg = config['train']
        self.device = device
        self.net = VTC(pretrained=True).to(device)
        self.normalize = Normalizer(device)
        self.loss = torch.nn.BCEWithLogitsLoss()
        self.phase = None
        self.optimizer = None

    def set_phase(self, phase):
        self.phase = phase
        self.net.backbone.set_freeze_early(phase == 1)
        self.net.train()
        if phase == 1:
            names = (('lr_last_stage', lambda n: n.startswith('backbone.')),
                     ('lr_head', lambda n: not n.startswith('backbone.')))
        else:
            names = (('lr_early_backbone',
                      lambda n: n.startswith('backbone.frozen_features.')),
                     ('lr_joint',
                      lambda n: not n.startswith('backbone.frozen_features.')))
        groups = []
        for key, belongs in names:
            params = [p for n, p in self.net.named_parameters()
                      if p.requires_grad and belongs(n)]
            groups.append({'params': params, 'lr': float(self.cfg[key]),
                           'base_lr': float(self.cfg[key])})
        self.optimizer = torch.optim.Adam(groups, lr=groups[-1]['lr'],
                                          weight_decay=0)

    def update_learning_rate(self, step):
        """Cosine schedule of the phase that contains `step` (1-based)."""
        freeze_iter = int(self.cfg['freeze_iter'])
        if self.phase == 1 and step > freeze_iter:
            self.set_phase(2)
        if self.phase == 1:
            phase_step, period = step, self.cfg['phase1_cosine_period']
        else:
            phase_step = step - freeze_iter
            period = self.cfg['phase2_cosine_period']
        eta = float(self.cfg['eta_min'])
        for group in self.optimizer.param_groups:
            group['lr'] = eta + 0.5 * (group['base_lr'] - eta) * (
                1 + math.cos(math.pi * phase_step / period))

    def train_step(self, frames, labels):
        self.optimizer.zero_grad()
        logits = self.net(frames.to(self.device))
        loss = self.loss(logits, labels.to(self.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),
                                       max_norm=float(self.cfg['grad_clip']))
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def predict(self, loader):
        self.net.eval()
        labels, scores = [], []
        for frames, label in loader:
            frames = self.normalize(frames.to(self.device))
            scores.append(torch.sigmoid(self.net(frames)).cpu())
            labels.append(label)
        self.net.train()
        return torch.cat(labels).flatten().numpy(), \
            torch.cat(scores).flatten().numpy()

    def save(self, folder, step):
        torch.save({k: v.cpu() for k, v in self.net.state_dict().items()},
                   os.path.join(folder, f'{step}.pth'))
        torch.save({'phase': self.phase,
                    'optimizer': self.optimizer.state_dict()},
                   os.path.join(folder, f'{step}_optimizer.pth'))

    def resume(self, folder):
        steps = [int(m.group(1)) for p in glob.glob(os.path.join(folder, '*.pth'))
                 if (m := re.fullmatch(r'(\d+)\.pth', os.path.basename(p)))]
        if not steps:
            self.set_phase(1)
            return 0
        step = max(steps)
        state = torch.load(os.path.join(folder, f'{step}.pth'),
                           map_location='cpu', weights_only=True)
        self.net.load_state_dict(state)
        saved = torch.load(os.path.join(folder, f'{step}_optimizer.pth'),
                           map_location='cpu', weights_only=False)
        self.set_phase(saved['phase'])
        self.optimizer.load_state_dict(saved['optimizer'])
        return step


def validation_sets(data):
    real = os.path.abspath(data['val_real_manifest'])
    fakes = [p for p in sorted(glob.glob(os.path.join(data['val_manifests'],
                                                      '*.csv')))
             if os.path.abspath(p) != real]
    return [(os.path.splitext(os.path.basename(p))[0],
             DataLoader(TestDataset(p, real, data['frame_root']),
                        batch_size=data['val_batch_size'],
                        num_workers=data['num_workers']))
            for p in fakes]


def validate(trainer, loaders, step, logger):
    results = []
    for name, loader in loaders:
        labels, scores = trainer.predict(loader)
        tpr = float(np.mean(scores[labels == 1] > 0.5))
        fpr = float(np.mean(scores[labels == 0] > 0.5))
        results.append(((tpr + 1 - fpr) / 2,
                        average_precision_score(labels, scores),
                        roc_auc_score(labels, scores)))
        logger.info(f'iter {step:,d} {name}: ACC {results[-1][0]:.4f} '
                    f'AP {results[-1][1]:.4f} AUROC {results[-1][2]:.4f}')
    mean = np.mean(results, axis=0)
    logger.info(f'iter {step:,d} Mean: ACC {mean[0]:.4f} AP {mean[1]:.4f} '
                f'AUROC {mean[2]:.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', default='options/train_vtc.json')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as stream:
        config = json.load(stream)
    data, cfg = config['data'], config['train']

    folder = os.path.join(config['output_root'], config['name'])
    model_dir = os.path.join(folder, 'models')
    os.makedirs(model_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(os.path.join(folder, 'train.log')),
                  logging.StreamHandler()])
    logger = logging.getLogger('vtc')
    logger.info(json.dumps(config, indent=2))

    seed = int(config['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda')
    trainer = Trainer(config, device)
    step = trainer.resume(model_dir)
    val_loaders = validation_sets(data)
    total = int(cfg['total_iter'])

    epoch = 0
    while step < total:
        # A new balanced subset of real and generated videos per epoch.
        dataset = TrainDataset(data['train_manifests'], data['frame_root'],
                               data['augmentation'])
        loader = DataLoader(dataset, batch_size=data['batch_size'],
                            shuffle=True, num_workers=data['num_workers'],
                            drop_last=True, pin_memory=True)
        for frames, labels in loader:
            if step >= total:
                break
            step += 1
            trainer.update_learning_rate(step)
            loss = trainer.train_step(frames, labels)
            if step % cfg['print_every'] == 0:
                logger.info(f'epoch {epoch} iter {step:,d} '
                            f'lr {trainer.optimizer.param_groups[-1]["lr"]:.3e} '
                            f'bce {loss:.3e}')
            if step % cfg['save_every'] == 0:
                trainer.save(model_dir, step)
            if step % cfg['val_every'] == 0:
                validate(trainer, val_loaders, step, logger)
        epoch += 1


if __name__ == '__main__':
    main()
