import os
import shutil

def move_images_up(src_root):
    # Find the Dataset folder inside the extracted directory
    for root, dirs, files in os.walk(src_root):
        if os.path.basename(root) == "Dataset":
            for class_dir in os.listdir(root):
                src_class = os.path.join(root, class_dir)
                dst_class = os.path.join(src_root, class_dir)
                if not os.path.exists(dst_class):
                    shutil.move(src_class, dst_class)
            print("Dataset structure fixed.")
            return
    print("No 'Dataset' folder found. Nothing changed.")

if __name__ == "__main__":
    dataset_path = "../dataset/Sign-Language-Digits-Dataset-master/Dataset"
    move_images_up(dataset_path)