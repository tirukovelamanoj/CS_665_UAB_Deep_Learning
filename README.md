# GAN for MNIST Handwritten Digit Generation

A Generative Adversarial Network (GAN) built with TensorFlow/Keras that learns to generate realistic handwritten digits by training on the MNIST dataset. This project was developed as the final project for **CS 665 - Deep Learning**.

## Authors

- **Manoj Tirukovela** (mtirukov)
- **Anirudh Ashok Patil** (apatil3)

## Project Overview

This project implements a GAN consisting of two competing neural networks:

- **Generator** — Takes random noise (128-dimensional latent vector) and produces 28x28 grayscale images resembling handwritten digits.
- **Discriminator** — Classifies images as real (from MNIST) or fake (from the Generator).

Both networks are trained adversarially for 350 epochs using a custom training loop with `tf.GradientTape`. Label smoothing noise is applied to improve training stability.

### Architecture

| Generator | Discriminator |
|-----------|---------------|
| Dense(256) + LeakyReLU | Flatten + Dropout(0.4) |
| Dense(512) + LeakyReLU | Dense(1024) + LeakyReLU + Dropout(0.4) |
| Dense(1024) + LeakyReLU | Dense(512) + LeakyReLU + Dropout(0.4) |
| Dense(784, tanh) + Reshape(28,28,1) | Dense(512) + LeakyReLU |
| | Dense(1, sigmoid) |

**Optimizer:** Adam (lr=0.0002, beta_1=0.5) for both networks

## Sample Generated Images

The `img/` directory contains sample images generated during training at various epochs, showing the progression of the generator's output quality.

## Getting Started

### Prerequisites

- Python 3.8+
- GPU recommended (CUDA-compatible) for training

### Installation

```bash
pip install -r requirements.txt
```

### Usage

**To generate digits using pre-trained weights:**

Open `GAN.ipynb` and run the cells under **Section 5 - Testing Generator**. This loads the saved `generator.h5` weights and generates new digit images.

**To train from scratch:**

Run all cells in `GAN.ipynb` sequentially. Create an `images/` folder in the project directory before training — the `ModelMonitor` callback saves generated samples every 50 epochs.

```bash
mkdir images
```

Training runs for 350 epochs on the MNIST dataset (60,000 images, batch size 256).

## Project Structure

```
CS_665_Deep_Learning/
├── GAN.ipynb            # Main notebook (model definition, training, testing)
├── GAN.html             # HTML export of the notebook
├── generator.h5         # Pre-trained generator weights
├── discriminator.h5     # Pre-trained discriminator weights
├── report.docx          # Project report
├── img/                 # Sample generated images from training
├── requirements.txt     # Python dependencies
├── LICENSE              # MIT License
└── README.md
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
