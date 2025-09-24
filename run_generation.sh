#!/bin/bash

python -m generate.generate_sequences_pose \
    checkpoints/train_cvae_upper_01192024/checkpoint_5000.pth.tar \
    --num_samples_per_action 5
