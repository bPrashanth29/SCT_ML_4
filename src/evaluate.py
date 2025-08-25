import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from data.dataset_loader import HandGestureDataset
from models.gesture_model import SimpleCNN

def evaluate():
    dataset_path = "/Users/prashanthbunkar/Desktop/SkillCraft/hand-gesture-recognition/dataset/Sign-Language-Digits-Dataset-master"
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = HandGestureDataset(dataset_path, transform=transform)
    num_classes = len(dataset.class_names)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = SimpleCNN(num_classes)
    model.load_state_dict(torch.load("gesture_model.pth"))
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f"Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    evaluate()