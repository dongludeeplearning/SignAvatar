#!/bin/bash

python -m evaluate.evaluate_cvae \
    checkpoints/train_cvae_upper_01192024/checkpoint_5000.pth.tar \
    --batch_size 20 \
    --niter 5
