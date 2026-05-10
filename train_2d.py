"""
Entraînement Classifieur 2D - Version Finale Corrigée
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import DEVICE
from datasets_2d import create_2d_datasets
from model_2d import FractureClassifier2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    print("="*85)
    print("🚀 Entraînement Classifieur 2D - Fracture Crânienne")
    print("="*85)

    train_dataset, val_dataset = create_2d_datasets()

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            num_workers=4, pin_memory=True)

    print(f"Train slices: {len(train_dataset)} | Val slices: {len(val_dataset)}")

    # Modèle
    model = FractureClassifier2D(dropout=0.5, pretrained=True).to(DEVICE)
    print(f"Modèle chargé avec {sum(p.numel() for p in model.parameters()):,} paramètres")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0

        for x, y in train_loader:                    # ← Corrigé : seulement 2 valeurs
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:                  # ← Corrigé : seulement 2 valeurs
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        val_acc = correct / total
        scheduler.step(val_acc)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:02d}/{args.epochs} | "
              f"Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Acc: {val_acc:.4f} | LR: {current_lr:.2e}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'epoch': epoch
            }, "outputs/fracture_classifier_2d.pth")
            print(f"   🏆 Nouveau meilleur modèle sauvegardé (Val Acc = {val_acc:.4f})")

    print(f"\n✅ Entraînement 2D terminé ! Meilleure Validation Accuracy : {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
