# Age-Detection-System
Real-time age detection using Python, OpenCV, Haar Cascade face detection, and a pre-trained Caffe deep learning model to estimate age ranges from webcam input.


## Features

- Real-time face detection using webcam
- Face detection using Haar Cascade classifier
- Age prediction using a pre-trained Caffe deep learning model
- Displays detected faces with bounding boxes
- Shows predicted age range on the video frame
- Live webcam processing

## Technologies Used

- Python
- OpenCV
- NumPy
- Deep Learning
- Caffe Model

## Age Categories

The model predicts one of the following age ranges:

- 0–2
- 4–6
- 8–12
- 15–20
- 25–32
- 38–43
- 48–53
- 60–100

## Project Structure

```text
Age-Detection/
│
├── main.py
├── age_net.caffemodel
├── age_deploy.prototxt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install opencv-python numpy
```

## How to Run

1. Clone this repository.
2. Download and place the required age detection model files in the project folder.
3. Install the dependencies.
4. Run the Python file:

```bash
python main.py
```

5. Allow webcam access.
6. The system will detect faces and display the estimated age range.
7. Press **Q** to exit.

## How It Works

1. Captures video from the webcam.
2. Converts each frame into grayscale.
3. Detects faces using Haar Cascade.
4. Extracts the detected face from the frame.
5. Preprocesses the face image using `blobFromImage()`.
6. Passes the processed image to the pre-trained Caffe model.
7. Predicts the age category with the highest probability.
8. Displays the predicted age range and bounding box.

## Project Objective

The objective of this project is to implement real-time face detection and age estimation using computer vision and deep learning techniques.

---

**Note:** This model predicts age ranges, not exact ages. Its predictions may vary depending on lighting, image quality, facial features, and camera conditions.
