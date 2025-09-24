#!/bin/bash

python -m train.train_stgcn \
    --dataset wlasl_smplx \
    --pose_rep smplx3d \
    --num_epochs 500 \
    --snapshot 100 \
    --batch_size 20 \
    --lr 0.0001 \
    --num_frames 60 \
    --sampling conseq \
    --sampling_step 1 \
    --glob \
    --folder checkpoints/STGCN_2025_pose_100
