# Deep Learning Labs

A collection of hands-on deep learning labs implemented in PyTorch, covering foundational to advanced topics.

## Labs

| # | Directory | Topic | Files |
|---|-----------|-------|-------|
| 1 | [01-linear-regression](01-linear-regression/) | Linear Regression & Collaborative Filtering | `linear_regression.py`, `linear_regression.ipynb` |
| 2 | [02-matrix-factorization](02-matrix-factorization/) | Gradient Descent Matrix Factorization & PCA | `matrix_factorization.py` |
| 3 | [03-optimization-algorithms](03-optimization-algorithms/) | Optimization Algorithms (Rastrigin, SGD, Adam) | `optimization_algorithms.py` |
| 4 | [04-feedforward-networks-mnist](04-feedforward-networks-mnist/) | Feedforward Neural Networks on MNIST | `feedforward_network.py` |
| 5 | [05-convolutional-neural-networks](05-convolutional-neural-networks/) | Convolutional Neural Networks | `convolutional_network.py` |
| 6 | [06-transfer-learning](06-transfer-learning/) | Transfer Learning with ResNet50 | `transfer_learning_resnet50.ipynb` |
| 7 | [07-sequence-to-sequence](07-sequence-to-sequence/) | Sequence-to-Sequence Models (RNN/LSTM) | `seq2seq.py` |
| 8 | [08-autoencoders-vae](08-autoencoders-vae/) | Autoencoders & Variational Autoencoders | `variational_autoencoder.ipynb` |

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- NumPy
- Matplotlib
- scikit-learn (for PCA labs)
- Jupyter (for `.ipynb` labs)

Install dependencies:

```bash
pip install torch torchvision numpy matplotlib scikit-learn jupyter
```

## Usage

Each lab is self-contained. Navigate into the lab directory and run the script or open the notebook:

```bash
# Run a Python lab
cd 03-optimization-algorithms
python optimization_algorithms.py

# Open a Jupyter notebook lab
cd 06-transfer-learning
jupyter notebook transfer_learning_resnet50.ipynb
```

## Topics Covered

- **Linear Regression** — gradient descent, closed-form solution, collaborative filtering with matrix factorization
- **Matrix Factorization** — low-rank approximation via gradient descent, PCA comparison
- **Optimization** — SGD, Momentum, Adam on non-convex landscapes (Rastrigin function)
- **Feedforward Networks** — MLP architecture, training on MNIST, hyperparameter tuning
- **Convolutional Neural Networks** — CNN design, custom datasets, training loops
- **Transfer Learning** — feature extraction with pretrained ResNet50, fine-tuning on boat classification
- **Sequence-to-Sequence** — RNN/LSTM encoder-decoder for sequence modeling
- **Autoencoders & VAE** — reconstruction loss, latent space visualization, variational inference
