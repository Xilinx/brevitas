# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import os

import torch

from brevitas_examples.bnn_pynq.bnn_pynq_train import parse_args
from brevitas_examples.bnn_pynq.trainer import Trainer


def _make_trainer(cmd_args):
    args = parse_args(cmd_args)
    args.datadir = os.path.abspath(args.datadir)
    return Trainer(args)


def test_bnn_pynq_resume_training(bnn_pynq_datasets, tmp_path):
    # Save a checkpoint the same way Trainer.checkpoint_best does during training.
    common_args = ['--network', 'TFC_1W1A', '--gpus', 'None', '--dry_run', '--num_workers', '0']
    trainer = _make_trainer(common_args)
    trainer.optimizer.param_groups[0]['lr'] = 0.005
    trainer.best_val_acc = 42.0
    checkpoints_dir = tmp_path / 'experiment' / 'checkpoints'
    checkpoints_dir.mkdir(parents=True)
    checkpoint = str(checkpoints_dir / 'checkpoint.tar')
    torch.save({
        'state_dict': trainer.model.state_dict(),
        'optim_dict': trainer.optimizer.state_dict(),
        'epoch': 7,
        'best_val_acc': trainer.best_val_acc},
               checkpoint)

    # Resuming training (no --evaluate) restores the optimizer and goes on with the next epoch.
    resumed = _make_trainer(common_args + ['--resume', checkpoint])
    assert resumed.starting_epoch == 8
    assert resumed.best_val_acc == 42.0
    assert resumed.optimizer.param_groups[0]['lr'] == 0.005
