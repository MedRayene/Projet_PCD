"""
Dataset CQ500 pour classification 3D de fractures crâniennes
Version améliorée : meilleure gestion des labels, augmentation 3D légère, et robustesse
"""

import os
import re
import numpy as np
import pandas as pd
import pydicom
import cv2
import torch
from torch.utils.data import Dataset

from config import (WINDOW_LEVEL, WINDOW_WIDTH, MAX_SLICES, IMG_SIZE,
                    CACHE_DIR, USE_CACHE, AUGMENT)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers DICOM
# ═══════════════════════════════════════════════════════════════════════════

def dicom_to_hu(dcm):
    """Convertit pixel_array en unités Hounsfield (HU)"""
    img = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
    return img * slope + intercept


def apply_window(img, level=WINDOW_LEVEL, width=WINDOW_WIDTH):
    """Applique windowing optimal pour visualisation des os crâniens"""
    img = img.astype(np.float32)
    mn = level - width / 2.0
    mx = level + width / 2.0
    return np.clip((img - mn) / (mx - mn + 1e-8), 0.0, 1.0)


def load_volume(files, max_slices=MAX_SLICES, img_size=IMG_SIZE):
    """
    Charge une série DICOM et retourne un tensor [1, D, H, W]
    """
    def _z(f):
        try:
            d = pydicom.dcmread(f, force=True, stop_before_pixels=True)
            if hasattr(d, "ImagePositionPatient"):
                return float(d.ImagePositionPatient[2])
            if hasattr(d, "InstanceNumber"):
                return float(d.InstanceNumber)
            return 0.0
        except:
            return 0.0

    # Tri par position Z
    files = sorted(files, key=_z)

    # Sous-échantillonnage si trop de slices
    if len(files) > max_slices:
        idx = np.linspace(0, len(files) - 1, max_slices, dtype=int)
        files = [files[i] for i in idx]

    volume = []
    for f in files:
        try:
            dcm = pydicom.dcmread(f, force=True)
            hu = dicom_to_hu(dcm)
            img = apply_window(hu)
            img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            volume.append(img)
        except Exception as e:
            print(f"⚠️ Erreur lecture {f}: {e}")
            continue

    # Padding si moins de slices
    while len(volume) < max_slices:
        volume.append(np.zeros((img_size, img_size), dtype=np.float32))

    arr = np.stack(volume[:max_slices]).astype(np.float32)
    return torch.tensor(arr).unsqueeze(0)   # [1, D, H, W]


# ═══════════════════════════════════════════════════════════════════════════
# Découverte des patients
# ═══════════════════════════════════════════════════════════════════════════

def _extract_patient_id(folder_path):
    """Extrait l'ID patient au format CQ500-CT-XXX"""
    m = re.search(r"CQ500CT(\d+)", folder_path, re.IGNORECASE)
    if m:
        return f"CQ500-CT-{m.group(1)}"
    return None


def scan_patients(data_dir, min_slices=30):
    """Scan récursif des dossiers contenant des séries DICOM"""
    candidates = {}
    for root, dirs, files in os.walk(data_dir):
        dicoms = [os.path.join(root, f) for f in files if f.lower().endswith(".dcm")]
        if len(dicoms) < min_slices:
            continue

        pid = _extract_patient_id(root)
        if pid is None:
            continue

        # Priorité aux séries de meilleure qualité
        if "0.625" in root.lower() or "thin" in root.lower():
            priority = 0
        elif "1.0mm" in root.lower() or "1mm" in root.lower():
            priority = 1
        else:
            priority = 5

        if pid not in candidates or priority < candidates[pid][0]:
            candidates[pid] = (priority, root, sorted(dicoms))

    patients = [
        {"id": pid, "folder": folder, "files": files}
        for pid, (_, folder, files) in candidates.items()
    ]

    print(f"✅ {len(patients)} patients uniques trouvés dans {data_dir}")
    return patients


# ═══════════════════════════════════════════════════════════════════════════
# Lecture des labels (reads.csv)
# ═══════════════════════════════════════════════════════════════════════════

def load_fracture_labels(csv_path, threshold=0.35):
    """
    Lit reads.csv avec détection automatique du format.
    Supporte les probabilités (CalvarialFracture) ou labels binaires.
    """
    if not os.path.isfile(csv_path):
        print(f"⚠️ Fichier labels non trouvé : {csv_path}")
        return {}

    df = pd.read_csv(csv_path)
    print(f"📋 Lecture de {len(df)} lignes dans reads.csv")

    # Détection colonne ID
    id_col = None
    for c in df.columns:
        if c.lower().strip() in ("name", "patient", "patient_id", "id"):
            id_col = c
            break
    if id_col is None:
        for c in df.columns:
            if df[c].astype(str).str.contains("CQ500", na=False).any():
                id_col = c
                break

    if id_col is None:
        raise RuntimeError("❌ Colonne ID patient introuvable dans reads.csv")

    # Colonnes fracture
    frac_cols = [c for c in df.columns if "fracture" in c.lower() or "calvarial" in c.lower()]
    if not frac_cols:
        raise RuntimeError(f"❌ Aucune colonne 'fracture' trouvée. Colonnes : {list(df.columns)}")

    # Détection du format (probabilités ou booléen)
    sample_col = frac_cols[0]
    is_probabilities = pd.api.types.is_numeric_dtype(df[sample_col]) and \
                       df[sample_col].nunique() > 3

    print(f"   Format détecté : {'PROBABILITÉS' if is_probabilities else 'BOOLÉEN'}")
    if is_probabilities:
        print(f"   Seuil appliqué : {threshold}")

    def _to_bool(v):
        if pd.isna(v):
            return None
        if is_probabilities:
            try:
                return float(v) >= threshold
            except:
                return None
        # Format booléen
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        s = str(v).strip().lower()
        if s in ("yes", "y", "true", "1", "1.0"):
            return True
        if s in ("no", "n", "false", "0", "0.0"):
            return False
        return None

    labels = {}
    for _, row in df.iterrows():
        pid_raw = str(row[id_col]).strip()
        m = re.search(r"CQ500CT(\d+)", pid_raw.replace("-", ""), re.IGNORECASE)
        if not m:
            continue
        pid_can = f"CQ500-CT-{m.group(1)}"

        votes = [b for c in frac_cols if (b := _to_bool(row[c])) is not None]
        if not votes:
            continue

        label = int(sum(votes) >= (len(votes) + 1) // 2)
        labels[pid_can] = max(labels.get(pid_can, 0), label)

    n_pos = sum(labels.values())
    print(f"   → {len(labels)} patients labellisés ({n_pos} positifs = {100*n_pos/max(1,len(labels)):.1f}%)")
    return labels


def match_patients_with_labels(patients, labels):
    """Ajoute les labels aux patients trouvés"""
    matched = []
    for p in patients:
        if p["id"] in labels:
            p["label"] = labels[p["id"]]
            matched.append(p)

    n_pos = sum(p.get("label", 0) for p in matched)
    print(f"✅ {len(matched)} patients appariés avec labels ({n_pos} positifs)")
    return matched


# ═══════════════════════════════════════════════════════════════════════════
# Dataset PyTorch
# ═══════════════════════════════════════════════════════════════════════════

class FractureClassifDataset(Dataset):
    def __init__(self, patients_with_labels, max_slices=MAX_SLICES,
                 augment=False, use_cache=True):
        self.patients = patients_with_labels
        self.max_slices = max_slices
        self.augment = augment
        self.use_cache = use_cache

    def __len__(self):
        return len(self.patients)

    def _cache_path(self, pid):
        return os.path.join(CACHE_DIR, f"{pid}_d{self.max_slices}.pt")

    def __getitem__(self, idx):
        p = self.patients[idx]
        cache = self._cache_path(p["id"])

        if self.use_cache and os.path.isfile(cache):
            try:
                vol = torch.load(cache, weights_only=True)
            except Exception:
                vol = load_volume(p["files"], self.max_slices)
                if self.use_cache:
                    torch.save(vol, cache)
        else:
            vol = load_volume(p["files"], self.max_slices)
            if self.use_cache:
                torch.save(vol, cache)

        # Augmentation légère 3D
        if self.augment:
            # Flip horizontal (gauche-droite)
            if torch.rand(1).item() < 0.5:
                vol = torch.flip(vol, dims=[3])

            # Ajout de bruit gaussien léger
            if torch.rand(1).item() < 0.4:
                noise = torch.randn_like(vol) * 0.015
                vol = (vol + noise).clamp(0.0, 1.0)

            # Rotation légère (90 degrés) sur les axes H/W
            if torch.rand(1).item() < 0.3:
                vol = torch.rot90(vol, k=1, dims=[2, 3])

        label = torch.tensor(p.get("label", 0), dtype=torch.long)
        return vol, label
