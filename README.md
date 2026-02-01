# Colored MNIST Challenge

This project tackles a variant of the MNIST digit classification problem where test images are increasingly degraded (easy, medium, hard). The goal is to design an effective convolutional neural network (CNN) and appropriate data preprocessing to maintain strong classification performance despite image degradation.

<p align="center">
  <img src="images/colored_mnist_sample_image.png" width="400">
</p>

## Approach

1. **Data Loading**
   - The dataset is provided as compressed `.gz` files containing colored MNIST images and labels.
   - Data is loaded using `gzip` and `pickle`, then wrapped into custom PyTorch `Dataset` classes.

2. **Preprocessing**
   - Two preprocessing strategies are explored:
     - Converting RGB images to grayscale to reduce sensitivity to color noise.
     - Keeping RGB channels and normalizing pixel values to `[0, 1]`.
   - Custom `Dataset` classes handle tensor conversion and normalization.

3. **Model Architecture**
   - A lightweight CNN built from scratch using PyTorch (no pretrained models).
   - Architecture includes:
     - Convolutional layers with `Tanh` activations
     - Max pooling and dropout for regularization
     - Fully connected layers for classification into 10 digit classes

4. **Training**
   - Models are trained using Cross-Entropy Loss and SGD optimizer.
   - Training is performed on GPU when available.
   - Accuracy is computed using a custom evaluation function.

5. **Evaluation & Inference**
   - Separate test datasets are used for each difficulty level (easy, medium, hard).
   - Predictions are generated and saved as `.npy` files for submission.
   - Sample predictions are visualized to qualitatively assess model behavior.


## Outcome
This project demonstrates how thoughtful preprocessing and a well-structured CNN can improve robustness against image degradation, making it a strong example of applied deep learning for computer vision.
