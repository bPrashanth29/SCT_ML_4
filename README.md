# Hand Gesture Recognition Project

This project implements a hand gesture recognition model that can accurately identify and classify different hand gestures from image or video data. The goal is to enable intuitive human-computer interaction and gesture-based control systems.

## Project Structure

```
hand-gesture-recognition
├── src
│   ├── data
│   │   └── dataset_loader.py
│   ├── models
│   │   └── gesture_model.py
│   ├── utils
│   │   └── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Installation

To set up the project, clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd hand-gesture-recognition
pip install -r requirements.txt
```

## Usage

1. **Loading the Dataset**: Use the `DatasetLoader` class from `src/data/dataset_loader.py` to load and preprocess your dataset.

2. **Training the Model**: Run the training script to train the gesture recognition model:
   ```bash
   python src/train.py
   ```

3. **Evaluating the Model**: After training, evaluate the model's performance using:
   ```bash
   python src/evaluate.py
   ```

4. **Making Predictions**: To make predictions on new images or video data, use the prediction script:
   ```bash
   python src/predict.py
   ```

## Model Architecture

The `GestureModel` class in `src/models/gesture_model.py` defines the architecture of the gesture recognition model. It includes methods for building and training the model.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue for any suggestions or improvements.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.