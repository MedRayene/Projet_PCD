"""
Dataset 2D complètement autonome pour éviter tout conflit avec l'ancien code
"""

import numpy as np
import torch
import cv2
import pydicom
from torch.utils.data import Dataset
import os
import re
import pandas as pd


# ====================== FONCTIONS DE PRÉTRAITEMENT ======================
def dicom_to_hu(dcm):
    img = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, "RescaleSlope", 1.0))
    intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
    return img * slope + intercept


def apply_window(img, level=400, width=1500):
    img = img.astype(np.float32)
    mn = level - width / 2.0
    mx = level + width / 2.0
    return np.clip((img - mn) / (mx - mn + 1e-8), 0.0, 1.0)


# ====================== FONCTIONS DE SCAN (copiées et simplifiées) ======================
def _extract_patient_id(folder_path):
    m = re.search(r"CQ500CT(\d+)", folder_path, re.IGNORECASE)
    if m:
        return f"CQ500-CT-{m.group(1)}"
    return None


def scan_patients(data_dir, min_slices=30):
    candidates = {}
    for root, dirs, files in os.walk(data_dir):
        dicoms = [os.path.join(root, f) for f in files if f.lower().endswith(".dcm")]
        if len(dicoms) < min_slices:
            continue
        pid = _extract_patient_id(root)
        if pid is None:
            continue
        candidates[pid] = (root, sorted(dicoms))

    patients = [
        {"id": pid, "folder": folder, "files": files}
        for pid, (folder, files) in candidates.items()
    ]
    print(f"✅ {len(patients)} patients uniques trouvés")
    return patients


def load_fracture_labels(csv_path, threshold=0.35):
    if not os.path.isfile(csv_path):
        print("⚠️ reads.csv non trouvé")
        return {}
    df = pd.read_csv(csv_path)
    labels = {}
    for _, row in df.iterrows():
        pid_raw = str(row.get('name', row.get('patient', '')))
        m = re.search(r"CQ500CT(\d+)", pid_raw.replace("-", ""), re.IGNORECASE)
        if m:
            pid = f"CQ500-CT-{m.group(1)}"
            # Prend la colonne CalvarialFracture si elle existe
            if 'CalvarialFracture' in df.columns:
                try:
                    labels[pid] = 1 if float(row['CalvarialFracture']) >= threshold else 0
                except:
                    labels[pid] = 0
    print(f"✅ {len(labels)} patients labellisés depuis reads.csv")
    return labels


def match_patients_with_labels(patients, labels):
    matched = []
    for p in patients:
        if p["id"] in labels:
            p["label"] = labels[p["id"]]
            matched.append(p)
    print(f"✅ {len(matched)} patients appariés avec labels")
    return matched


# ====================== DATASET 2D ======================
class Fracture2DDataset(Dataset):
    def __init__(self, patients, is_train=True):
        self.samples = []
        for patient in patients:
            label = patient.get("label", 0)
            for dicom_path in patient["files"]:
                self.samples.append((dicom_path, label))

        print(f"✅ Dataset 2D créé : {len(self.samples)} slices")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        dicom_path, label = self.samples[idx]
        dcm = pydicom.dcmread(dicom_path, force=True)
        hu = dicom_to_hu(dcm)
        img = apply_window(hu)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        img = np.stack([img, img, img], axis=0)
        return torch.from_numpy(img).float(), torch.tensor(label, dtype=torch.long)


def create_2d_datasets(val_split=0.20):
    patients = scan_patients("data")
    labels = load_fracture_labels("data/reads.csv", threshold=0.35)
    patients = match_patients_with_labels(patients, labels)

    val_size = int(len(patients) * val_split)
    train_size = len(patients) - val_size

    import torch
    train_p, val_p = torch.utils.data.random_split(patients, [train_size, val_size], 
                                                   generator=torch.Generator().manual_seed(42))

    return Fracture2DDataset(list(train_p)), Fracture2DDataset(list(val_p))
