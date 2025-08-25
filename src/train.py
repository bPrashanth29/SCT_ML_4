import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from data.dataset_loader import HandGestureDataset
from models.gesture_model import SimpleCNN

def main():
    dataset_path = "/Users/prashanthbunkar/Desktop/SkillCraft/hand-gesture-recognition/dataset/Sign-Language-Digits-Dataset-master"
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = HandGestureDataset(dataset_path, transform=transform)
    num_classes = len(dataset.class_names)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = SimpleCNN(num_classes)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):  # Small number of epochs for demo
        model.train()
        running_loss = 0.0
        for images, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {running_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), "gesture_model.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    main()