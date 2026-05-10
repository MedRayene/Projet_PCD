"""
Modèle 2D pour détection de fractures crâniennes
Utilise EfficientNet-B3 (bon compromis performance/vitesse)
"""

import torch
import torch.nn as nn
from torchvision import models


class FractureClassifier2D(nn.Module):
    def __init__(self, dropout=0.5, pretrained=True):
        super().__init__()
        
        # EfficientNet-B3 pré-entraîné (très bon pour le médical)
        self.backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Remplacer la dernière couche
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        return self.backbone(x)

    def get_cam_target_layer(self):
        """Pour Grad-CAM 2D"""
        return self.backbone.features[-1]   # dernière couche de features
