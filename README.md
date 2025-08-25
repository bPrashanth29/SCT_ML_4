# Hand Gesture Recognition Project

This project implements a hand gesture recognition model that can accurately identify and classify different hand gestures from image or video data. The goal is to enable intuitive human-computer interaction and gesture-based control systems.

## Project Structure

```
hand-gesture-recognition
├── dataset
│   └── Sign-Language-Digits-Dataset-master
│       ├── 0
│       ├── 1
│       ├── ...
│       └── 9
├── src
│   ├── data
│   │   └── dataset_loader.py
│   ├── models
│   │   └── gesture_model.py
│   ├── train.py
│   ├── evaluate.py
│   └── webcam_predict.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd hand-gesture-recognition
pip install -r requirements.txt
```

## Dataset

This project uses the [Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset).  
To download and set up the dataset automatically, run:

```bash
python src/download_dataset.py
```

After downloading, ensure your dataset structure is as shown above, with digit folders (`0`, `1`, ..., `9`) inside `Sign-Language-Digits-Dataset-master`.

## Usage

1. **Training the Model**  
   Train the gesture recognition model:
   ```bash
   python src/train.py
   ```

2. **Evaluating the Model**  
   Evaluate the model's performance:
   ```bash
   python src/evaluate.py
   ```

3. **Real-Time Prediction with Webcam**  
   Predict hand gestures in real time using your webcam:
   ```bash
   python src/webcam_predict.py
   ```
   > **Note:** On macOS, you may need to run this from Terminal.app and grant camera permissions.

## Model Architecture

The model is defined in `src/models/gesture_model.py` as a simple CNN using PyTorch.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.