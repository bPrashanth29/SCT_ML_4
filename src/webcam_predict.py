import cv2
import torch
from torchvision import transforms
from models.gesture_model import SimpleCNN
from data.dataset_loader import HandGestureDataset
import numpy as np

# Load class names from your dataset
dataset_path = "../dataset/Sign-Language-Digits-Dataset-master"
dummy_dataset = HandGestureDataset(dataset_path)
class_names = dummy_dataset.class_names

# Load model
num_classes = len(class_names)
model = SimpleCNN(num_classes)
model.load_state_dict(torch.load("gesture_model.pth"))
model.eval()

# Define preprocessing
preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw a rectangle for ROI (Region of Interest)
    x1, y1, x2, y2 = 100, 100, 324, 324
    roi = frame[y1:y2, x1:x2]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # Preprocess ROI
    img = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    img = preprocess(img)
    img = img.unsqueeze(0)  # Add batch dimension

    # Predict
    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
        label = class_names[predicted.item()]

    # Display prediction
    cv2.putText(frame, f'Predicted: {label}', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()