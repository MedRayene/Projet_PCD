"""
Skull Fracture Detector 2D — Extension 3D Slicer (CORRIGÉ)
═══════════════════════════════════════════════════════════
Pipeline :
  1. Charge le VOLUME DICOM COMPLET (toutes les slices, pas juste 1)
  2. Pour chaque slice axiale → modèle 2D + Grad-CAM
  3. Empile les heatmaps en volume 3D synchronisé avec le CT
  4. Affiche en 4 vues avec navigation slice par slice

Corrections vs version précédente :
  ✅ Lecture du volume DICOM complet via pydicom + sort par Z
  ✅ Heatmap 3D : 1 carte par slice axiale (navigable au slider)
  ✅ Synchronisation géométrique CT ↔ heatmap (même grille)
  ✅ Palette Cold→Hot custom (pas Inferno qui peut manquer)
  ✅ Layout 4 vues automatique
  ✅ Centrage sur le pic de la heatmap
  ✅ Affichage probabilités moyenne + max
"""
import os
import numpy as np
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
)


# ═══════════════════════════════════════════════════════════════════════════
class FractureDetector_2d(ScriptedLoadableModule):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent.title = "Skull Fracture Detector 2D"
        self.parent.categories = ["Segmentation"]
        self.parent.contributors = ["Rayene"]
        self.parent.helpText = (
            "Détection de fractures crâniennes par EfficientNet-B3 2D + Grad-CAM. "
            "Affiche une heatmap 3D navigable slice par slice."
        )


# ═══════════════════════════════════════════════════════════════════════════
class FractureDetector_2dWidget(ScriptedLoadableModuleWidget):

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        import qt

        panel = qt.QGroupBox("🧠 Skull Fracture Detector 2D")
        panel.setStyleSheet("QGroupBox { font-weight: bold; font-size: 13px; }")
        layout = qt.QFormLayout(panel)

        # Modèle .pth
        self.modelPathEdit = qt.QLineEdit()
        self.modelPathEdit.setPlaceholderText("fracture_classifier_2d.pth")
        btnModel = qt.QPushButton("📂")
        btnModel.setFixedWidth(36)
        btnModel.clicked.connect(lambda: self._selectFile(self.modelPathEdit, "*.pth"))
        rowM = qt.QHBoxLayout()
        rowM.addWidget(self.modelPathEdit); rowM.addWidget(btnModel)
        wM = qt.QWidget(); wM.setLayout(rowM)
        layout.addRow("Modèle (.pth) :", wM)

        # DICOM
        self.dicomPathEdit = qt.QLineEdit()
        self.dicomPathEdit.setPlaceholderText("/chemin/CT 0.625mm/")
        btnDicom = qt.QPushButton("📂")
        btnDicom.setFixedWidth(36)
        btnDicom.clicked.connect(lambda: self._selectDir(self.dicomPathEdit))
        rowD = qt.QHBoxLayout()
        rowD.addWidget(self.dicomPathEdit); rowD.addWidget(btnDicom)
        wD = qt.QWidget(); wD.setLayout(rowD)
        layout.addRow("Dossier DICOM :", wD)

        # Opacité
        self.opacitySlider = qt.QSlider(qt.Qt.Horizontal)
        self.opacitySlider.setRange(0, 100)
        self.opacitySlider.setValue(55)
        self.opacityLabel = qt.QLabel("0.55")
        self.opacityLabel.setFixedWidth(40)
        self.opacitySlider.valueChanged.connect(
            lambda v: self.opacityLabel.setText(f"{v/100:.2f}"))
        rowO = qt.QHBoxLayout()
        rowO.addWidget(self.opacitySlider); rowO.addWidget(self.opacityLabel)
        wO = qt.QWidget(); wO.setLayout(rowO)
        layout.addRow("Opacité Heatmap :", wO)

        # Lissage
        self.smoothSlider = qt.QSlider(qt.Qt.Horizontal)
        self.smoothSlider.setRange(0, 30)
        self.smoothSlider.setValue(10)
        self.smoothLabel = qt.QLabel("1.0")
        self.smoothLabel.setFixedWidth(40)
        self.smoothSlider.valueChanged.connect(
            lambda v: self.smoothLabel.setText(f"{v/10:.1f}"))
        rowS = qt.QHBoxLayout()
        rowS.addWidget(self.smoothSlider); rowS.addWidget(self.smoothLabel)
        wS = qt.QWidget(); wS.setLayout(rowS)
        layout.addRow("Lissage (σ) :", wS)

        # Focus os
        self.boneFocus = qt.QCheckBox("Focus sur l'os crânien")
        self.boneFocus.setChecked(True)
        layout.addRow("Filtrage :", self.boneFocus)

        # Volume rendering 3D
        self.render3D = qt.QCheckBox("Activer le rendu 3D")
        self.render3D.setChecked(True)
        layout.addRow("Vue 3D :", self.render3D)

        # Bouton
        self.btnRun = qt.QPushButton("🔍  Lancer la Détection")
        self.btnRun.setStyleSheet(
            "background-color:#2ecc71; color:white; font-weight:bold; "
            "padding:10px; font-size:13px; border-radius:5px;")
        self.btnRun.clicked.connect(self.runDetection)
        layout.addRow(self.btnRun)

        # Résultat
        self.resultLabel = qt.QLabel("")
        self.resultLabel.setStyleSheet(
            "padding:8px; border:1px solid #aaa; border-radius:4px; "
            "background:#f0f0f0;")
        self.resultLabel.setWordWrap(True)
        layout.addRow("Résultat :", self.resultLabel)

        # Statut
        self.statusLabel = qt.QLabel("Prêt.")
        self.statusLabel.setStyleSheet("color:gray; padding:4px;")
        self.statusLabel.setWordWrap(True)
        layout.addRow("Statut :", self.statusLabel)

        self.layout.addWidget(panel)

    def _selectFile(self, edit, filter_str):
        import qt
        path = qt.QFileDialog.getOpenFileName(None, "Sélectionner", "", filter_str)
        if isinstance(path, tuple):
            path = path[0]
        if path:
            edit.setText(path)

    def _selectDir(self, edit):
        import qt
        path = qt.QFileDialog.getExistingDirectory(None, "Dossier DICOM")
        if path:
            edit.setText(path)

    def runDetection(self):
        self.btnRun.setEnabled(False)
        self.statusLabel.setText("⏳ Initialisation...")
        self.resultLabel.setText("")
        slicer.app.processEvents()
        try:
            logic = FractureDetector_2dLogic()
            result = logic.run(
                model_path     = self.modelPathEdit.text,
                dicom_folder   = self.dicomPathEdit.text,
                opacity        = self.opacitySlider.value / 100.0,
                smooth_sigma   = self.smoothSlider.value / 10.0,
                bone_focus     = self.boneFocus.isChecked(),
                enable_3d      = self.render3D.isChecked(),
                status_fn      = self._updateStatus,
            )
            if result is not None:
                self._showResult(result)
        except Exception as e:
            self.statusLabel.setText(f"❌ Erreur : {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.btnRun.setEnabled(True)

    def _updateStatus(self, msg):
        self.statusLabel.setText(msg)
        slicer.app.processEvents()

    def _showResult(self, r):
        mean_prob = r["mean_prob"]
        max_prob  = r["max_prob"]
        n_high    = r["n_high_slices"]
        n_total   = r["n_total_slices"]

        # Verdict basé sur la probabilité MAX (plus pertinent en 2D agrégé)
        if max_prob > 0.7:
            verdict = "⚠️  FRACTURE PROBABLE"
            color = "#c0392b"
        elif max_prob > 0.5:
            verdict = "❓ Suspect"
            color = "#e67e22"
        else:
            verdict = "✅ Probablement saine"
            color = "#27ae60"

        self.resultLabel.setText(
            f"{verdict}\n"
            f"Probabilité moyenne : {mean_prob*100:.1f}%\n"
            f"Probabilité MAX     : {max_prob*100:.1f}%\n"
            f"Slices suspectes    : {n_high}/{n_total}"
        )
        self.resultLabel.setStyleSheet(
            f"padding:8px; border:2px solid {color}; border-radius:4px; "
            f"background:white; color:{color}; font-weight:bold;")


# ═══════════════════════════════════════════════════════════════════════════
class FractureDetector_2dLogic(ScriptedLoadableModuleLogic):

    # ────────────────────────────────────────────────────────────────────
    # POINT D'ENTRÉE PRINCIPAL
    # ────────────────────────────────────────────────────────────────────
    def run(self, model_path, dicom_folder, opacity, smooth_sigma,
            bone_focus, enable_3d, status_fn):

        if not os.path.isfile(model_path):
            status_fn("❌ Modèle introuvable !")
            return None
        if not os.path.isdir(dicom_folder):
            status_fn("❌ Dossier DICOM invalide !")
            return None

        import torch
        import torch.nn.functional as F
        import pydicom
        import cv2

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        status_fn(f"⏳ Chargement modèle ({device})...")

        # ── 1. MODÈLE EFFICIENTNET-B3 ────────────────────────────────────
        model = self._build_efficientnet_b3().to(device)
        ckpt = torch.load(model_path, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as e:
            status_fn(f"❌ Architecture incompatible : {e}")
            return None
        model.eval()
        status_fn(f"✅ Modèle EfficientNet-B3 chargé")

        # ── 2. LECTURE DU VOLUME DICOM COMPLET ───────────────────────────
        status_fn("📂 Lecture du volume DICOM complet...")
        files = sorted([
            os.path.join(dicom_folder, f)
            for f in os.listdir(dicom_folder)
            if f.lower().endswith(".dcm")
        ])
        if not files:
            status_fn("❌ Aucun fichier .dcm")
            return None

        # Lire toutes les slices, trier par Z, calculer spacing
        slices_data = []
        for f in files:
            try:
                dcm = pydicom.dcmread(f, force=True)
                z = self._get_z_position(dcm)
                slices_data.append((z, dcm, f))
            except Exception:
                continue

        if not slices_data:
            status_fn("❌ Aucune slice valide")
            return None

        # Trier par Z
        slices_data.sort(key=lambda t: t[0])
        n_slices = len(slices_data)
        status_fn(f"   → {n_slices} slices DICOM lues")

        # Récupérer spacing
        first = slices_data[0][1]
        pixel_spacing = list(getattr(first, "PixelSpacing", [1.0, 1.0]))
        # Z spacing : différence entre slices consécutives
        if len(slices_data) >= 2:
            z_step = abs(slices_data[1][0] - slices_data[0][0])
            if z_step < 0.01:
                z_step = float(getattr(first, "SliceThickness", 1.0))
        else:
            z_step = float(getattr(first, "SliceThickness", 1.0))

        spacing = (float(pixel_spacing[0]),  # X
                   float(pixel_spacing[1]),  # Y
                   float(z_step))            # Z

        status_fn(f"   Spacing : {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm")

        # ── 3. EMPILER LES SLICES DANS UN VOLUME ─────────────────────────
        status_fn("🧊 Construction du volume CT...")
        ct_volume_full = []     # [D, H_orig, W_orig] — pour Slicer
        ct_resized_for_net = [] # [D, 224, 224] — pour le modèle

        for _, dcm, _ in slices_data:
            hu = self._dicom_to_hu(dcm)
            img_win = self._apply_window(hu, level=400, width=1500)
            ct_volume_full.append(img_win)
            ct_resized_for_net.append(
                cv2.resize(img_win, (224, 224), interpolation=cv2.INTER_AREA))

        # Vérifier que toutes les slices ont la même taille (sinon padder)
        H_orig, W_orig = ct_volume_full[0].shape
        for i, sl in enumerate(ct_volume_full):
            if sl.shape != (H_orig, W_orig):
                # Resize à la taille de la première
                ct_volume_full[i] = cv2.resize(sl, (W_orig, H_orig))

        ct_3d = np.stack(ct_volume_full).astype(np.float32)            # [D, H, W]
        ct_resized = np.stack(ct_resized_for_net).astype(np.float32)   # [D, 224, 224]

        # ── 4. INFÉRENCE + GRAD-CAM PAR SLICE ────────────────────────────
        status_fn(f"🔍 Inférence sur {n_slices} slices...")
        probs = []
        heatmaps_small = []   # heatmaps en 224×224

        # Hooks Grad-CAM
        target_layer = self._get_target_layer(model)
        activations_holder = {}
        gradients_holder = {}

        def fwd_hook(_, __, out):
            activations_holder["a"] = out

        def bwd_hook(_, __, grad_out):
            gradients_holder["g"] = grad_out[0]

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)

        try:
            # Normalisation ImageNet (le modèle est pré-entraîné)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

            for i in range(n_slices):
                if i % 20 == 0:
                    status_fn(f"   Slice {i+1}/{n_slices}...")

                # Préparer slice : [3, 224, 224]
                slice_resized = ct_resized[i]
                slice_3ch = np.stack([slice_resized]*3, axis=0)
                tensor = torch.from_numpy(slice_3ch).float().unsqueeze(0).to(device)
                tensor = (tensor - mean) / std

                # Forward + backward pour Grad-CAM
                tensor.requires_grad_(True)
                model.zero_grad()
                logits = model(tensor)
                prob = float(torch.softmax(logits, dim=1)[0, 1].cpu().detach().numpy())
                probs.append(prob)

                # Backward sur le score de la classe 1 (fracture)
                score = logits[0, 1]
                score.backward()

                # Compute Grad-CAM
                a = activations_holder["a"]   # [1, C, h, w]
                g = gradients_holder["g"]     # [1, C, h, w]
                weights = g.mean(dim=[2, 3], keepdim=True)
                cam = (weights * a).sum(dim=1, keepdim=True)
                cam = F.relu(cam)
                cam = F.interpolate(cam, size=(224, 224),
                                     mode='bilinear', align_corners=False)
                cam_np = cam.squeeze().detach().cpu().numpy()

                # Pondérer la heatmap par la probabilité (slices basses = atténuées)
                cam_np = cam_np * prob

                heatmaps_small.append(cam_np)
        finally:
            h1.remove()
            h2.remove()

        # ── 5. RESIZE LES HEATMAPS À LA TAILLE DU CT ─────────────────────
        status_fn("📐 Synchronisation géométrique des heatmaps...")
        heatmap_3d = np.zeros_like(ct_3d, dtype=np.float32)
        for i in range(n_slices):
            heatmap_3d[i] = cv2.resize(
                heatmaps_small[i], (W_orig, H_orig),
                interpolation=cv2.INTER_CUBIC)

        # Normalisation globale
        if heatmap_3d.max() > 0:
            heatmap_3d = heatmap_3d / heatmap_3d.max()

        # ── 6. POST-PROCESSING ───────────────────────────────────────────
        status_fn("🎨 Post-processing...")
        heatmap_3d = self._postprocess(
            heatmap_3d, ct_3d,
            sigma=smooth_sigma,
            focus_on_bone=bone_focus)

        # ── 7. AFFICHAGE 4 VUES ──────────────────────────────────────────
        status_fn("📊 Affichage 4 vues...")
        self._display_4views(
            ct_3d, heatmap_3d, spacing, opacity, enable_3d)

        # ── 8. STATISTIQUES ──────────────────────────────────────────────
        mean_prob = float(np.mean(probs))
        max_prob  = float(np.max(probs))
        n_high    = sum(1 for p in probs if p > 0.5)

        status_fn(f"✅ Terminé — moyenne {mean_prob*100:.1f}% | max {max_prob*100:.1f}%")

        return {
            "mean_prob": mean_prob,
            "max_prob": max_prob,
            "n_high_slices": n_high,
            "n_total_slices": n_slices,
        }

    # ════════════════════════════════════════════════════════════════════
    # HELPERS DICOM
    # ════════════════════════════════════════════════════════════════════
    def _get_z_position(self, dcm):
        if hasattr(dcm, "ImagePositionPatient"):
            try:
                return float(dcm.ImagePositionPatient[2])
            except Exception:
                pass
        if hasattr(dcm, "InstanceNumber"):
            try:
                return float(dcm.InstanceNumber)
            except Exception:
                pass
        return 0.0

    def _dicom_to_hu(self, dcm):
        img = dcm.pixel_array.astype(np.float32)
        slope     = float(getattr(dcm, "RescaleSlope", 1.0))
        intercept = float(getattr(dcm, "RescaleIntercept", 0.0))
        return img * slope + intercept

    def _apply_window(self, img, level=400, width=1500):
        img = img.astype(np.float32)
        mn = level - width / 2.0
        mx = level + width / 2.0
        return np.clip((img - mn) / (mx - mn + 1e-8), 0.0, 1.0)

    # ════════════════════════════════════════════════════════════════════
    # POST-PROCESSING DE LA HEATMAP
    # ════════════════════════════════════════════════════════════════════
    def _postprocess(self, heatmap, ct, sigma=1.0, focus_on_bone=True):
        """
        - Lissage gaussien 3D
        - Masquage du fond (air autour du crâne)
        - Optionnel : focus sur l'os (CT > seuil)
        """
        try:
            from scipy.ndimage import gaussian_filter
            if sigma > 0.1:
                heatmap = gaussian_filter(heatmap.astype(np.float32),
                                           sigma=(sigma, sigma, sigma))
        except ImportError:
            pass

        # Masquer le fond
        body_mask = (ct > 0.05).astype(np.float32)
        h = heatmap * body_mask

        # Focus sur l'os (CT > 0.55 = os dense)
        if focus_on_bone:
            bone_mask = (ct > 0.55).astype(np.float32)
            # Garde 100% sur l'os, atténue à 30% sur les tissus mous
            h = h * (0.3 + 0.7 * bone_mask)

        if h.max() > 0:
            h = h / h.max()
        return h.astype(np.float32)

    # ════════════════════════════════════════════════════════════════════
    # ARCHITECTURE EFFICIENTNET-B3 (matching model_2d.py)
    # ════════════════════════════════════════════════════════════════════
    def _build_efficientnet_b3(self):
        import torch
        import torch.nn as nn
        from torchvision import models

        backbone = models.efficientnet_b3(weights=None)
        num_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)
        )

        # Wrap dans une classe pour matcher la state_dict avec préfixe "backbone."
        class FractureClassifier2D(nn.Module):
            def __init__(self, bb):
                super().__init__()
                self.backbone = bb
            def forward(self, x):
                return self.backbone(x)

        return FractureClassifier2D(backbone)

    def _get_target_layer(self, model):
        """Dernière couche de features d'EfficientNet-B3."""
        return model.backbone.features[-1]

    # ════════════════════════════════════════════════════════════════════
    # AFFICHAGE 4 VUES
    # ════════════════════════════════════════════════════════════════════
    def _display_4views(self, ct_np, heatmap_np, spacing,
                        overlay_opacity=0.55, enable_3d=True):
        # Nettoyer les anciens nodes
        for name in ("CT_Crane", "Heatmap_Fracture", "FractureLUT"):
            old = slicer.mrmlScene.GetFirstNodeByName(name)
            if old:
                slicer.mrmlScene.RemoveNode(old)

        # Transposer : numpy [D, H, W] → VTK/Slicer [W, H, D]
        ct_slicer  = np.ascontiguousarray(np.transpose(ct_np,      (2, 1, 0)))
        heat_slicer = np.ascontiguousarray(np.transpose(heatmap_np, (2, 1, 0)))

        sz = ct_slicer.shape   # (W, H, D)

        # ─── Volume CT ──────────────────────────────────────────────────
        ct_node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "CT_Crane")
        ct_node.CreateDefaultDisplayNodes()
        slicer.util.updateVolumeFromArray(ct_node, ct_slicer)
        ct_node.SetSpacing(spacing[0], spacing[1], spacing[2])
        ct_node.SetOrigin(
            -sz[0] * spacing[0] / 2.0,
            -sz[1] * spacing[1] / 2.0,
            -sz[2] * spacing[2] / 2.0
        )
        ctd = ct_node.GetDisplayNode()
        ctd.SetAutoWindowLevel(False)
        ctd.SetWindowLevel(1.0, 0.5)
        ctd.SetInterpolate(True)
        ctd.SetAndObserveColorNodeID("vtkMRMLColorTableNodeGrey")

        # ─── Volume Heatmap ─────────────────────────────────────────────
        hm_node = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLScalarVolumeNode", "Heatmap_Fracture")
        hm_node.CreateDefaultDisplayNodes()
        slicer.util.updateVolumeFromArray(hm_node, heat_slicer)
        # ⚡ MÊME spacing et origin que le CT (synchronisation géométrique)
        hm_node.SetSpacing(spacing[0], spacing[1], spacing[2])
        hm_node.SetOrigin(
            -sz[0] * spacing[0] / 2.0,
            -sz[1] * spacing[1] / 2.0,
            -sz[2] * spacing[2] / 2.0
        )
        hmd = hm_node.GetDisplayNode()
        hmd.SetAutoWindowLevel(False)
        hmd.SetWindowLevelMinMax(0.05, 1.0)   # Ignore les valeurs < 0.05 (bruit)
        hmd.SetInterpolate(True)
        hmd.SetAndObserveColorNodeID(self._get_fracture_lut().GetID())

        # ─── Layout 4 vues ──────────────────────────────────────────────
        lm = slicer.app.layoutManager()
        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)

        for color, orient in (("Red", "Axial"),
                              ("Yellow", "Sagittal"),
                              ("Green", "Coronal")):
            sw = lm.sliceWidget(color)
            if sw is None:
                continue
            cn = sw.sliceLogic().GetSliceCompositeNode()
            cn.SetBackgroundVolumeID(ct_node.GetID())
            cn.SetForegroundVolumeID(hm_node.GetID())
            cn.SetForegroundOpacity(overlay_opacity)
            cn.SetLabelVolumeID(None)
            cn.SetLinkedControl(True)

            sn = sw.mrmlSliceNode()
            if   orient == "Axial":    sn.SetOrientationToAxial()
            elif orient == "Sagittal": sn.SetOrientationToSagittal()
            else:                       sn.SetOrientationToCoronal()

        slicer.util.resetSliceViews()

        # ─── Centrer sur le pic Grad-CAM ────────────────────────────────
        if heatmap_np.max() > 0:
            d_idx, h_idx, w_idx = np.unravel_index(
                np.argmax(heatmap_np), heatmap_np.shape)
            ras_x = (w_idx - sz[0] / 2.0) * spacing[0]
            ras_y = (h_idx - sz[1] / 2.0) * spacing[1]
            ras_z = (d_idx - sz[2] / 2.0) * spacing[2]
            for color in ("Red", "Yellow", "Green"):
                sw = lm.sliceWidget(color)
                if sw is None:
                    continue
                sw.mrmlSliceNode().JumpSliceByCentering(ras_x, ras_y, ras_z)

        # ─── Volume rendering 3D ────────────────────────────────────────
        if enable_3d:
            try:
                vrLogic = slicer.modules.volumerendering.logic()
                disp = vrLogic.CreateDefaultVolumeRenderingNodes(ct_node)
                disp.SetVisibility(True)
                vp = disp.GetVolumePropertyNode()
                preset = vrLogic.GetPresetByName("CT-Bone")
                if preset:
                    vp.Copy(preset)
                for i in range(lm.threeDViewCount):
                    v = lm.threeDWidget(i).threeDView()
                    v.resetFocalPoint()
                    v.resetCamera()
            except Exception as e:
                print(f"⚠️  3D rendering : {e}")

    def _get_fracture_lut(self):
        """Palette Cold→Hot custom (bleu → vert → jaune → rouge)."""
        existing = slicer.mrmlScene.GetFirstNodeByName("FractureLUT")
        if existing:
            return existing

        N = 256
        ct = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLColorTableNode", "FractureLUT")
        ct.SetTypeToUser()
        ct.SetNumberOfColors(N)

        # Stops : (position 0-1, (R, G, B))
        stops = [
            (0.00, (0.00, 0.00, 0.30)),   # bleu très sombre
            (0.20, (0.00, 0.20, 0.80)),   # bleu
            (0.40, (0.00, 0.70, 0.90)),   # cyan
            (0.55, (0.20, 0.85, 0.20)),   # vert
            (0.70, (1.00, 0.95, 0.00)),   # jaune
            (0.85, (1.00, 0.45, 0.00)),   # orange
            (1.00, (1.00, 0.05, 0.05)),   # rouge
        ]

        for i in range(N):
            t = i / (N - 1)
            r = g = b = 0.0
            for k in range(len(stops) - 1):
                t0, c0 = stops[k]
                t1, c1 = stops[k + 1]
                if t0 <= t <= t1:
                    a = (t - t0) / (t1 - t0 + 1e-8)
                    r = c0[0] + a * (c1[0] - c0[0])
                    g = c0[1] + a * (c1[1] - c0[1])
                    b = c0[2] + a * (c1[2] - c0[2])
                    break
            ct.SetColor(i, r, g, b, 1.0)

        return ct
