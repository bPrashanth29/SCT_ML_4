import os
import cv2
from torch.utils.data import Dataset

class HandGestureDataset(Dataset):
    def __init__(self, dataset_path="../dataset/Sign-Language-Digits-Dataset-master", transform=None):
        self.dataset_path = dataset_path
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_names = sorted(os.listdir(dataset_path))
        print(f"Class folders found: {self.class_names}")
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
        for idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(dataset_path, class_name)
            if not os.path.isdir(class_dir):
                print(f"Skipping non-directory: {class_dir}")
                continue
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(valid_exts):
                    img_path = os.path.join(class_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(idx)
        print(f"Total images found: {len(self.images)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise RuntimeError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image, label