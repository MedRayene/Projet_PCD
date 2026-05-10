"""
predict_2d.py - Version Finale Totalement Autonome
Plus aucune dépendance problématique à l'ancien datasets.py
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import nibabel as nib
import re
import pandas as pd
from torchvision import transforms

from config import DEVICE, NIFTI_DIR
from model_2d import FractureClassifier2D


# ====================== FONCTIONS DE BASE ======================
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


# ====================== CHARGEMENT VOLUME (remplace load_volume) ======================
def load_volume_simple(files, max_slices=64, img_size=128):
    """Version simplifiée et autonome de load_volume"""
    def get_z(f):
        try:
            d = pydicom.dcmread(f, force=True, stop_before_pixels=True)
            if hasattr(d, "ImagePositionPatient"):
                return float(d.ImagePositionPatient[2])
            if hasattr(d, "InstanceNumber"):
                return float(d.InstanceNumber)
            return 0.0
        except:
            return 0.0

    import pydicom
    files = sorted(files, key=get_z)

    if len(files) > max_slices:
        idx = np.linspace(0, len(files)-1, max_slices, dtype=int)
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
            print(f"Erreur lecture {f}: {e}")
            continue

    while len(volume) < max_slices:
        volume.append(np.zeros((img_size, img_size), dtype=np.float32))

    arr = np.stack(volume).astype(np.float32)
    return torch.tensor(arr).unsqueeze(0)  # [1, D, H, W]


# ====================== FONCTIONS PATIENT ======================
def scan_patients(data_dir, min_slices=30):
    candidates = {}
    for root, dirs, files in os.walk(data_dir):
        dicoms = [os.path.join(root, f) for f in files if f.lower().endswith(".dcm")]
        if len(dicoms) < min_slices:
            continue
        m = re.search(r"CQ500CT(\d+)", root, re.IGNORECASE)
        if m:
            pid = f"CQ500-CT-{m.group(1)}"
            candidates[pid] = (root, sorted(dicoms))

    patients = [{"id": pid, "folder": folder, "files": files} for pid, (folder, files) in candidates.items()]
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
            if 'CalvarialFracture' in df.columns:
                try:
                    labels[pid] = 1 if float(row['CalvarialFracture']) >= threshold else 0
                except:
                    labels[pid] = 0
    print(f"✅ {len(labels)} patients labellisés")
    return labels


def match_patients_with_labels(patients, labels):
    matched = []
    for p in patients:
        if p["id"] in labels:
            p["label"] = labels[p["id"]]
            matched.append(p)
    print(f"✅ {len(matched)} patients appariés avec labels")
    return matched


# ====================== GRAD-CAM ======================
def compute_gradcam_2d(model, img_tensor):
    activations = {}
    gradients = {}

    def fwd_hook(_, __, out): activations["a"] = out
    def bwd_hook(_, __, grad_out): gradients["g"] = grad_out[0]

    h1 = model.get_cam_target_layer().register_forward_hook(fwd_hook)
    h2 = model.get_cam_target_layer().register_full_backward_hook(bwd_hook)

    try:
        img_tensor = img_tensor.requires_grad_(True)
        model.zero_grad()
        logits = model(img_tensor)
        target = logits[0, 1]
        target.backward()

        a = activations["a"]
        g = gradients["g"]
        weights = g.mean(dim=[2, 3], keepdim=True)
        cam = (weights * a).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=img_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        h1.remove()
        h2.remove()

    return cam


# ====================== MAIN ======================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_id", type=str, required=True)
    args = parser.parse_args()

    # Chargement modèle
    model_path = "outputs/fracture_classifier_2d.pth"
    if not os.path.exists(model_path):
        print(f"❌ Modèle non trouvé : {model_path}")
        return

    model = FractureClassifier2D(dropout=0.5, pretrained=False).to(DEVICE)
    ckpt = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()
    print("✅ Modèle 2D chargé avec succès")

    # Chargement patient
    patients = scan_patients("data")
    labels = load_fracture_labels("data/reads.csv", threshold=0.35)
    patients = match_patients_with_labels(patients, labels)

    p = next((pat for pat in patients if pat["id"] == args.patient_id), None)
    if not p:
        print(f"❌ Patient {args.patient_id} non trouvé")
        return

    print(f"\n📋 Analyse patient : {p['id']}")

    # Chargement volume (version locale)
    volume = load_volume_simple(p["files"])
    ct_np = volume.squeeze(0).numpy()
    print(f"   Volume chargé : {ct_np.shape[0]} slices")

    transform = transforms.Normalize(mean=[0.5], std=[0.5])

    heatmaps = []
    probs = []

    print("🔍 Calcul des heatmaps slice par slice...")

    for i in range(ct_np.shape[0]):
        slice_img = ct_np[i]
        slice_resized = cv2.resize(slice_img, (224, 224), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(np.stack([slice_resized]*3)).float().unsqueeze(0).to(DEVICE)
        tensor = transform(tensor)

        with torch.no_grad():
            logits = model(tensor)
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            probs.append(prob)

        cam = compute_gradcam_2d(model, tensor)
        heatmaps.append(cam)

        if i % 30 == 0:
            print(f"   Slice {i+1}/{ct_np.shape[0]} traitée")

    mean_prob = np.mean(probs)
    print(f"\n📊 Probabilité moyenne de fracture : {mean_prob*100:.1f}%")

    # Boost + lissage
    heatmaps = np.array(heatmaps)
    heatmaps = np.power(heatmaps, 1.8)
    heatmaps = np.clip(heatmaps, 0.0, 1.0)
    from scipy.ndimage import gaussian_filter
    heatmaps = gaussian_filter(heatmaps, sigma=(0.8, 1.0, 1.0))

    if heatmaps.max() > 0:
        heatmaps /= heatmaps.max()

    # Export
    os.makedirs(NIFTI_DIR, exist_ok=True)
    ct_path = os.path.join(NIFTI_DIR, f"{p['id']}_ct.nii.gz")
    heat_path = os.path.join(NIFTI_DIR, f"{p['id']}_gradcam.nii.gz")

    def export_nifti(data, path):
        data_t = np.transpose(data, (2, 1, 0)).astype(np.float32)
        nib.save(nib.Nifti1Image(data_t, np.eye(4)), path)
        print(f"💾 Sauvegardé : {path}")

    export_nifti(ct_np, ct_path)
    export_nifti(heatmaps, heat_path)

    print(f"\n✅ Export terminé ! Vérifie le dossier : {NIFTI_DIR}")


# Version locale de load_volume
def load_volume_simple(files, max_slices=64, img_size=128):
    def get_z(f):
        try:
            d = pydicom.dcmread(f, force=True, stop_before_pixels=True)
            if hasattr(d, "ImagePositionPatient"):
                return float(d.ImagePositionPatient[2])
            if hasattr(d, "InstanceNumber"):
                return float(d.InstanceNumber)
            return 0.0
        except:
            return 0.0

    import pydicom
    files = sorted(files, key=get_z)

    if len(files) > max_slices:
        idx = np.linspace(0, len(files)-1, max_slices, dtype=int)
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
            print(f"Erreur sur {f}: {e}")
            continue

    while len(volume) < max_slices:
        volume.append(np.zeros((img_size, img_size), dtype=np.float32))

    arr = np.stack(volume).astype(np.float32)
    return torch.tensor(arr).unsqueeze(0)


if __name__ == "__main__":
    main()
