"""
Configuration pour le pipeline 2D Skull Fracture Detector
Version propre et minimaliste
"""

import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Chemins
DATA_DIR        = os.path.join(BASE_DIR, "data")
LABELS_CSV      = os.path.join(DATA_DIR, "reads.csv")

OUTPUT_DIR      = os.path.join(BASE_DIR, "outputs")
CLF_MODEL_2D_PATH = os.path.join(OUTPUT_DIR, "fracture_classifier_2d.pth")
NIFTI_DIR       = os.path.join(OUTPUT_DIR, "nifti")
CACHE_DIR       = os.path.join(OUTPUT_DIR, "cache")

for d in (DATA_DIR, OUTPUT_DIR, NIFTI_DIR, CACHE_DIR):
    os.makedirs(d, exist_ok=True)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparamètres 2D
IMG_SIZE_2D     = 224
BATCH_SIZE_2D   = 16
EPOCHS_2D       = 30
LR_2D           = 1e-4
DROPOUT_2D      = 0.5
VAL_SPLIT       = 0.20
SEED            = 42

# Windowing CT
WINDOW_LEVEL    = 400
WINDOW_WIDTH    = 1500

print(f"✅ Configuration 2D chargée - Device: {DEVICE}")
