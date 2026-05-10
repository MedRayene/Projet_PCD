"""
Fine-tuning avec vrais labels YOLO (.txt)
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
from PIL import Image

from model_2d import FractureClassifier2D
from config import DEVICE


class YOLOFineTuneDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        
        self.image_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        self.labels = {}
        for img_file in self.image_files:
            label_file = img_file.replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt')
            label_path = os.path.join(labels_dir, label_file)
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                self.labels[img_file] = 1 if len(lines) > 0 else 0   # 1 si il y a au moins une box
            else:
                self.labels[img_file] = 0

        print(f"✅ Chargé {len(self.image_files)} images | Positifs : {sum(self.labels.values())}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_file)
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[img_file]
        return image, torch.tensor(label, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo_root", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print("="*90)
    print("🚀 Fine-tuning avec labels YOLO (.txt)")
    print("="*90)

    train_images = os.path.join(args.yolo_root, "train", "images")
    train_labels = os.path.join(args.yolo_root, "train", "labels")
    valid_images = os.path.join(args.yolo_root, "valid", "images")
    valid_labels = os.path.join(args.yolo_root, "valid", "labels")

    train_dataset = YOLOFineTuneDataset(train_images, train_labels, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]))

    val_dataset = YOLOFineTuneDataset(valid_images, valid_labels, transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = FractureClassifier2D(dropout=0.5, pretrained=False).to(DEVICE)
    
    # Charger ton modèle précédent
    model_path = "outputs/fracture_classifier_2d.pth"
    if os.path.exists(model_path):
        ckpt = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print("✅ Modèle précédent chargé")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        val_acc = correct / total
        scheduler.step(val_acc)

        print(f"Epoch {epoch+1:02d}/{args.epochs} | Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state_dict': model.state_dict()}, "outputs/fracture_classifier_2d_finetuned.pth")
            print("   🏆 Meilleur modèle sauvegardé")

    print(f"\n✅ Fine-tuning terminé ! Meilleure Val Acc : {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
