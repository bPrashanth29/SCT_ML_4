import os
import requests
import zipfile

def download_and_extract(url, extract_to):
    local_zip = "hand_gesture_dataset.zip"
    print("Downloading dataset...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(local_zip, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print("Extracting dataset...")
    with zipfile.ZipFile(local_zip, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    os.remove(local_zip)
    print("Done.")

if __name__ == "__main__":
    # Example: A small hand gesture dataset (replace with a larger one if needed)
    url = "https://github.com/ardamavi/Sign-Language-Digits-Dataset/archive/refs/heads/master.zip"
    extract_to = "../dataset"
    os.makedirs(extract_to, exist_ok=True)
    download_and_extract(url, extract_to)