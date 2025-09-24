# SignAvatar Project

SignAvatar is a transformer-based framework that reconstructs and generates expressive 3D sign language motions at the word level, enhanced by curriculum learning and supported by our newly introduced ASL3DWord dataset.
 

🔗 **Paper**: [SignAvatar: Sign Language 3D Motion Reconstruction and Generation](https://ieeexplore.ieee.org/abstract/document/10581934?casa_token=0mF3DYMN1oIAAAAA:UnPv1V07DZpcNYlsj43wd15LPumOvZa3NQMQGBb0weerGxDp94Ljimdf_p9mFKXuba8N4R1Z3kU)  
This repository contains the **official implementation** of the above paper.  

---

## 📁 Project Structure

```
SignAvatar/
├── blender_app/                    # Blender integration and visualization
│   ├── data_format/               # Generated data formats (excluded from Git)              
│   ├── blender_format.py          # Blender data format utilities
│   ├── BlenderSignAverateFrontView.py
│   └── BlenderSignAverateSideView.py
├── checkpoints/                    # Model checkpoints (need to download)
│   ├── STGCN_01192024_pose_100/   # STGCN model checkpoints
│   ├── train_cvae_upper_01192024/ # CVAE model checkpoints
│   ├── train_cvae_upper_01192024_ablation/
├── dataset/                        # Dataset handling and processing
│   ├── data/                      # Dataset files (excluded from Git)
│   │   ├── word_pkl_103/          # Processed pose data
│   │   │   ├── test/
│   │   │   └── train/
│   │   ├── word_projection/       # Word projection mappings
│   │   └── WLASL_v0.3.json       
│   ├── dataset.py                 # Dataset classes and utilities
│   ├── get_dataset.py
│   └── WLASL.py                   # WLASL dataset specific handling
├── evaluate/                       # Model evaluation and metrics
│   ├── stgcn/                     # STGCN evaluation tools
│   │   ├── accuracy.py
│   │   ├── diversity.py
│   │   ├── evaluate.py
│   │   └── fid.py
│   ├── evaluate_cvae.py
│   ├── stgcn_eval.py
│   └── tools.py
├── generate/                       # Sequence generation scripts
├── models/                         # Model architectures and implementations
│   ├── architectures/            
│   ├── modeltype/                 # Model type definitions
│   │   ├── cae.py                 # Conditional AutoEncoder
│   │   └── cvae.py                # Conditional Variational AutoEncoder
│   ├── smplx/                     # SMPLX body model (excluded from Git)
│   │   ├── SMPLX_MALE.pkl         # 520MB - Download separately
│   │   ├── SMPLX_FEMALE.pkl       # 520MB - Download separately
│   │   ├── SMPLX_NEUTRAL.pkl      # 519MB - Download separately
│   │   └── *.npz files            # 104MB each - Download separately
│   ├── tools/                     # Model utilities
│   ├── get_model.py
│   ├── rotation2xyz.py
│   └── smpl.py                    # SMPL body model utilities
├── parser/                         # Command line argument parsing
├── recognition/                    # Sign language recognition models
│   ├── models/
│   ├── compute_accuracy.py
│   └── get_model.py
├── train/                          # Training scripts and utilities
│   ├── train_cvae.py              # CVAE training
│   ├── trainer.py                 # Training utilities
│   └── train_stgcn.py             # STGCN training
├── utils/                          # General utilities
├── visualize/                      # Visualization tools

├── config.py                       # Configuration settings
├── environment.yaml               # Conda environment specification
├── run_evaluate_cvae.sh           # CVAE evaluation script
├── run_generation.sh              # Generation script
├── run_train_cvae.sh              # CVAE training script
└── run_train_stgcn.sh             # STGCN training script
```


## 📥 Required Downloads

### 1. SMPLX Models (Required - ~1.5GB total)
```bash
# Download SMPLX body models for mesh generation
mkdir -p models/smplx
# Download from: https://smpl-x.is.tue.mpg.de/
# Required files:
# - SMPLX_MALE.pkl (520MB)
# - SMPLX_FEMALE.pkl (520MB)  
# - SMPLX_NEUTRAL.pkl (519MB)
# - SMPLX_*.npz files (104MB each)
```

### 2. Pre-trained Model Checkpoints
```bash
# Download pre-trained model weights
mkdir -p checkpoints/
# Available checkpoints:
# - train_cvae_upper_2025/checkpoint_0000.pth.tar (69MB)
# - train_cvae_upper_01192024/checkpoint_5000.pth.tar (69MB)
# - STGCN_01192024_pose_100/checkpoint_0500.pth.tar (13MB)
```

### 3. WLASL Dataset
```bash
# WLASL_v0.3.json (12MB) is included in the repository
# Only need to download processed pose data:
mkdir -p dataset/data/word_pkl_103
# Download processed pose data files
```

## 🚀 Quick Start

### Installation
```bash
# 1. Clone the repository
git clone <repository-url>
cd SignAvatar

# 2. Create conda environment
conda env create -f environment.yaml
conda activate signavatar

# 3. Download required files (see section above)
# 4. Verify installation
python -c "import torch; print('PyTorch version:', torch.__version__)"
```

### Training
```bash
# Train CVAE model
bash run_train_cvae.sh

# Train STGCN model  
bash run_train_stgcn.sh
```

### Generation
```bash
# Generate pose sequences
bash run_generation.sh

# Generate 3D meshes
python generate/generate_sequences_mesh.py
```

### Evaluation
```bash
# Evaluate CVAE model
bash run_evaluate_cvae.sh
```

## 📖 Citation
If you use this code or dataset in your research, please cite our accompanying paper:

```bash
@inproceedings{dong2024signavatar,
  title={Signavatar: Sign language 3d motion reconstruction and generation},
  author={Dong, Lu and Chaudhary, Lipisha and Xu, Fei and Wang, Xiao and Lary, Mason and Nwogu, Ifeoma},
  booktitle={2024 IEEE 18th International Conference on Automatic Face and Gesture Recognition (FG)},
  pages={1--10},
  year={2024},
  organization={IEEE}
}
```

## 📜 License  

This project is released under the **CC BY-NC 4.0 License** — for research and educational use only.  