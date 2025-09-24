#!/bin/bash

python -m train.train_cvae \
    --modelname cvae_transformer_rc_kl \
    --pose_rep smplx3d \
    --lambda_kl 1e-5 \
    --jointstype vertices \
    --batch_size 100 \
    --num_frames 60 \
    --num_layers 8 \
    --lr 0.0001 \
    --glob \
    --no-vertstrans \
    --dataset wlasl_smplx \
    --num_epochs 5000 \
    --snapshot 100 \
    --folder checkpoints/train_cvae_upper_2025