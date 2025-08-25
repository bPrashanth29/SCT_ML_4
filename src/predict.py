from models.gesture_model import GestureModel
import cv2
import numpy as np

def predict_gesture(image_path):
    model = GestureModel()
    model.load_weights('path_to_trained_model_weights.h5')  # Load the trained model weights

    # Load and preprocess the image
    image = cv2.imread(image_path)
    image = cv2.resize(image, (model.input_shape[1], model.input_shape[0]))  # Resize to model input shape
    image = image.astype('float32') / 255.0  # Normalize the image
    image = np.expand_dims(image, axis=0)  # Add batch dimension

    # Make prediction
    predictions = model.predict(image)
    predicted_class = np.argmax(predictions, axis=1)

    return predicted_class[0]  # Return the predicted gesture class

if __name__ == "__main__":
    # Example usage
    gesture_class = predict_gesture('path_to_input_image.jpg')
    print(f'Predicted Gesture Class: {gesture_class}')