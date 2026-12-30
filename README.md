# MNIST Handwritten Digit Recognition

A handwritten digit recognition project built with a Convolutional Neural Network (CNN) using TensorFlow/Keras. The project includes a Jupyter notebook for dataset preparation, model training and evaluation, a saved Keras model, and a Streamlit web app where users can upload a digit image and view the prediction.

## Live Demo

**Streamlit App:** https://mnist-handwritten-digit-recognition.streamlit.app/

Upload a PNG or JPEG image containing one handwritten digit (0–9). The app converts it to grayscale, resizes it to 28 × 28 pixels, normalizes the pixel values, and sends it to the trained model. It displays the predicted digit, confidence score, and probability for each digit.

> The model was trained on MNIST-style images: 28 × 28 grayscale images with a dark background and a light digit. If your uploaded image has a dark digit on a light background, select **Invert colors** in the app.

## Project Structure

```text
mnist-handwritten-digit-recognition/
│
├── app.py                         # Streamlit application
├── mnist_digit_recognition.ipynb  # Data preparation, CNN training and evaluation
├── mnist_digit_recognition.keras  # Trained Keras model
├── requirements.txt               # Python dependencies
├── .gitignore                     # Files and folders excluded from Git
└── README.md                      # Project documentation
```

The local `.venv/` virtual environment should not be committed to GitHub.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pandas
- Streamlit
- Pillow (PIL)
- OpenCV (used in the notebook for sample-image preprocessing)

## Dataset

This project uses the **MNIST handwritten digit dataset**, available through `tf.keras.datasets.mnist`.

- Training set: 60,000 images
- Test set: 10,000 images
- Image dimensions: 28 × 28 pixels
- Color: grayscale
- Classes: digits 0 through 9

The image arrays are expanded to include a single channel and normalized by dividing pixel values by 255.

## CNN Model Architecture

The notebook defines a Sequential CNN with the following layers:

| Layer | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Convolution | 128 filters, 3 × 3 kernel, ReLU, same padding, stride 2 |
| Max pooling | 2 × 2 |
| Convolution | 64 filters, 3 × 3 kernel, ReLU, same padding, stride 2 |
| Max pooling | 2 × 2 |
| Convolution | 32 filters, 3 × 3 kernel, ReLU, same padding, stride 2 |
| Flatten | Converts feature maps to a one-dimensional vector |
| Dense | 128 units, ReLU |
| Output | 10 units, Softmax (one for each digit) |

### Model Compilation

- **Optimizer:** Adam
- **Loss:** Sparse categorical cross-entropy
- **Metric:** Accuracy

The model is trained for 10 epochs.

## Results

The saved notebook output records the following final evaluation on the MNIST test set:

| Metric | Result |
|---|---:|
| Test accuracy | **98.48%** |
| Test loss | **0.0639** |

The notebook also includes a sample prediction for a handwritten digit image. In the recorded run, the model predicted **8** with approximately **99.996% confidence**.

Results can vary if the model is retrained, depending on the training run and environment.

**Evaluation note:** In the current notebook, `test_imgs` and `test_labels` are supplied as `validation_data` during training and are also passed to `model.evaluate()`. Therefore, the validation metrics shown during training use the same dataset as the final test evaluation; they are not a separate validation-set measurement.

## Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/HarshalVora86/mnist-handwritten-digit-recognition.git
cd mnist-handwritten-digit-recognition
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Streamlit app

```bash
streamlit run app.py
```

Streamlit will provide a local URL (usually `http://localhost:8501`) to open the application in your browser.

## Run the Notebook

Open `mnist_digit_recognition.ipynb` in Jupyter Notebook or VS Code with the Jupyter extension. Run the cells in order to load MNIST, preprocess the images, build and train the CNN, evaluate it, and test a sample digit image. The notebook's sample-prediction cell reads `digit_8.png` from the current working directory, so add that image to the repository root before running that cell (or change the image path in the notebook).

## Notes

- Keep `app.py` and `mnist_digit_recognition.keras` in the same directory. The app loads the model file from the directory containing `app.py`.
- The app accepts PNG, JPG, and JPEG files containing a single digit.
- Prediction quality may be affected by image size, digit placement, background, contrast, and handwriting style.
- Do not upload the `.venv/` folder or temporary notebook files to GitHub.

## Author

**Harshal Vora**

- GitHub: https://github.com/HarshalVora86