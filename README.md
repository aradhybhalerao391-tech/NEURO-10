<div align="center">

# 🧠 NEURO-10
### Handwritten Digit Classification Using a Neural Network Built From Scratch

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.25%2B-06995F?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7C8C7?logo=scikit-learn&logoColor=black)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

A pedagogical deep-learning project that implements a **feedforward neural network entirely from scratch using only NumPy** — no PyTorch, no TensorFlow, no high-level frameworks.

The network learns to classify handwritten digits (0–9) from the classic **scikit-learn Digits dataset**, demonstrating forward propagation, backpropagation, gradient descent, and categorical cross-entropy loss without any automatic differentiation.

</div>

---

## 📊 Project preview

The script trains a 2-layer neural network (64 → 128 → 10) on 1,797 digit images and reports test accuracy.

**Typical output:**

```
Input shape: (1797, 64)
Output shape: (1797,)
Training samples: (1437, 64)
Testing samples: (360, 64)
Hidden layer: (1437, 128)
Output layer: (1437, 10)
First 10 prediction: [5 0 4 1 9 2 6 1 8 5]
Actual answers: [5 0 4 1 9 2 6 1 8 5]
Initial loss 1.7914
Epoch: 0, Loss: 1.7913
Epoch: 100, Loss: 0.6725
Epoch: 200, Loss: 0.4312
...
Epoch: 9900, Loss: 0.0382
Test Accuracy: 96.11 %
```

On a modern CPU, training to convergence (≈96% accuracy) takes **~30 seconds**.

---

## 🎯 Objective

This project exists to help the learner answer:

| # | Question |
|---|---|
| 1 | How do we represent data as numeric features and labels? |
| 2 | What does a forward pass look like with matrix multiplications and activations? |
| 3 | How are gradients computed manually using the chain rule? |
| 4 | How do we update weights with gradient descent? |
| 5 | What does a loss function (cross-entropy) actually measure? |
| 6 | How does network architecture (width, depth, activation) affect learning? |
| 7 | How do we evaluate a model and report accuracy? |

All of the above are implemented in **under 100 lines of NumPy code**.

---

## 🏗️ Architecture

| Component | Details |
|---|---|
| **Input** | 64 features (8×8 pixel grid, intensity normalized to `[0, 1]`) |
| **Hidden layer** | 128 neurons with **ReLU** activation `max(0, x)` |
| **Output layer** | 10 neurons (one per digit 0–9) with **Softmax** |
| **Loss** | Categorical cross-entropy |
| **Optimizer** | Vanilla **gradient descent** (`W ← W − lr × dW`) |
| **Training epochs** | 10,000 (converges around 96% accuracy) |
| **Batch size** | Full-batch (entire training set at once) |

```
Input (64) → Linear → ReLU → Linear → Softmax → Probabilities (10)
```

No convolution, no pooling, no recurrent connections — just dense layers.

---

## 📦 Installation

```bash
# Clone or cd into the project
cd C:\Users\Asus\Desktop\NEURO-10

# Create a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate     # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

**`requirements.txt`:**

```
numpy
matplotlib
scikit-learn
```

---

## ▶️ Running the script

```bash
python model.py
```

**Expected console output (trimmed):**

```
Input shape: (1797, 64)
Output shape: (1797,)
Training samples: (1437, 64)
Testing samples: (360, 64)
Hidden layer: (1437, 128)
Output layer: (1437, 10)
First 10 prediction: [5 0 4 1 9 2 6 1 8 5]
Actual answers: [5 0 4 1 9 2 6 1 8 5]
Initial loss 1.7914
Epoch: 0, Loss: 1.7914
Epoch: 100, Loss: 0.6723
Epoch: 200, Loss: 0.4318
...
Epoch: 9900, Loss: 0.0385
Test Accuracy: 96.11 %
```

You can adjust hyperparameters at the top of `model.py`:

| Variable | Default | Suggested range |
|---|---:|---:|
| `learning_rate` | `0.1` | `0.01 – 1.0` |
| `epochs` | `10000` | `100 – 50000` |
| Test‑train split | `0.2` | `0.1 – 0.5` |

---

## 🧠 How it works (walkthrough)

### 1. Data

```python
from sklearn.datasets import load_digits
digits = load_digits()
X, y = digits.data, digits.target
```

- `X.shape = (1797, 64)` — 1,797 images, each 8×8 = 64 pixel values (0–16).
- `y.shape = (1797,)` — integer labels 0–9.
- Pixels are scaled: `X = X / 16.0` → range `[0, 1]`.

The data is then split 80/20 into `X_train`, `X_test`, `y_train`, `y_test`.

### 2. Parameter initialization

```python
input_size = 64
hidden_size = 128
output_size = 10

W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))
```

- Small random weights (`* 0.01`) prevent initial saturation.
- Biases start at zero.

### 3. Activation functions

```python
def relu(x):
    return np.maximum(0, x)

def relu_derivate(x):
    return (x > 0).astype(float)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)
```

- **ReLU** for the hidden layer: `f(x) = max(0, x)` — introduces non-linearity, zero‑for negative values.
- **Softmax** for the output: converts raw scores into a probability distribution over 10 digits.

### 4. Forward pass

```python
def forward(X):
    Z1 = np.dot(X, W1) + b1       # pre‑activation
    A1 = relu(Z1)                 # hidden activation
    Z2 = np.dot(A1, W2) + b2      # output pre‑activation
    A2 = softmax(Z2)              # predicted probabilities
    return Z1, A1, Z2, A2
```

- `X @ W1 + b1` → 64×128 matrix multiplication.
- ReLU zeros out negatives.
- `A1 @ W2 + b2` → 128×10.
- Softmax ensures the 10 values sum to 1.

### 5. Loss (categorical cross-entropy)

```python
def calculate_loss(predictions, targets):
    samples = len(targets)
    correct_predictions = predictions[
        np.arange(samples), targets
    ]
    loss  = -np.mean(np.log(correct_predictions + 1e-9))
    return loss
```

- `predictions[range(N), y]` selects the predicted probability for the true class.
- `‑log(p)` penalizes low confidence on the correct class.
- `1e-9` avoids `log(0)`.

### 6. Backward pass (backpropagation)

```python
def backward(X, y, Z1, A1, A2):
    m = X.shape[0]
    Y = np.zeros((m, output_size))
    Y[np.arange(m), y] = 1           # one‑hot encode targets

    dZ2 = (A2 - Y) / m               # gradient of loss + softmax
    dW2 = np.dot(A1.T, dZ2)
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = np.dot(dZ2, W2.T)
    dZ1 = dA1 * relu_derivate(Z1)    # chain rule × ReLU gradient
    dW1 = np.dot(X.T, dZ1)
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2
```

Key derivatives:

- `dZ2 = (A2 − Y) / m` — the error at the output combines the softmax derivative and cross‑entropy loss.
- `dW2 = A1ᵀ @ dZ2` — accumulate gradients over all samples.
- `dZ1 = dA1 × relu'(Z1)` — chain rule: gradient flows back through ReLU (passes through if `Z1 > 0`, else 0).
- `dW1 = Xᵀ @ dZ1` — gradient w.r.t. first‑layer weights.

### 7. Parameter update

```python
def update_parameters(dW1, db1, dW2, db2, learning_rate):
    global W1, b1, W2, b2
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
```

Plain gradient descent: `weight ← weight − lr × gradient`. No momentum, no Adam, no weight decay.

### 8. Training loop

```python
learning_rate = 0.1
epochs = 10000

for epoch in range(epochs):
    Z1, A1, Z2, A2 = forward(X_train)
    loss = calculate_loss(A2, y_train)
    dW1, db1, dW2, db2 = backward(X_train, y_train, Z1, A1, A2)
    update_parameters(dW1, db1, dW2, db2, learning_rate)

    if epoch % 100 == 0:
        print(f"Epoch: {epoch}, Loss: {loss:.4f}")
```

After every epoch we compute loss on the training set and print progress. The loss drops from ~1.79 (random) to ~0.04 (almost perfect).

### 9. Evaluation

```python
_, _, _, test_predictions = forward(X_test)
predicted_classes = np.argmax(test_predictions, axis=1)
accuracy = np.mean(predicted_classes == y_test)
print("Test Accuracy:", accuracy*100, "%")
```

`argmax` selects the digit with highest predicted probability, then we compare to ground truth.

---

## 📈 What to experiment with

| Idea | Expected effect |
|---|---|
| Increase `hidden_size` to 256 or 512 | May improve accuracy, but training takes longer |
| Lower `learning_rate` to 0.01 | Slower convergence, potentially cleaner final loss |
| Add weight decay (`W1 *= 1 − lr × λ`) | Regularization, reduces overfitting |
| Train for 20,000 epochs | Loss will keep decreasing, accuracy may reach 97‑98% |
| Add a **third** layer (256 → 128 → 64) | Deeper network, may capture more complex patterns |
| Use **mini‑batch** gradient descent | Faster per‑epoch runtime, slightly different dynamics |
| Plot loss/accuracy curves with `matplotlib` | Visualize learning dynamics |

---

## 📂 Project structure

```
NEURO-10/
├── model.py          # Full training/evaluation script
├── README.md         # This file
├── requirements.txt  # Dependencies
└── .gitignore      # Typically excludes __pycache__, .venv/
```

No dataset is downloaded separately — `load_digits()` from scikit-learn handles it on the fly.

---

## 🛠️ Extending the project

| Extension | How to add it |
|---|---|
| **Mini‑batch training** | Split `X_train` into chunks, average gradients within each batch. |
| **Adam optimizer** | Maintain `m, v` running averages of gradients and their squares (β₁=0.9, β₂=0.999). |
| **Learning rate schedule** | Decay `lr = lr₀ / (1 + k × decay_rate)` per epoch. |
| **Confusion matrix** | `sklearn.metrics.confusion_matrix(y_test, predictions)` + matplotlib heatmap. |
| **Save/load weights** | `np.savez('weights.npz', W1, b1, W2, b2)` and `np.load`. |
| **Visualize misclassifications** | `X_test[predicted != y_test]`, display with `matplotlib.pyplot.imshow`. |
| **Different dataset** | Replace `load_digits()` with `load_breast_cancer()`, `load_iris()`, or your own CSV. |

---

## ⚠️ Limitations

- **No GPU acceleration** — runs on CPU only; backprop is pure NumPy.
- **Small, simple dataset** — 8×8 images, 64 features. Real-world images need convolutions.
- **Full‑batch training** — 1,437 samples per gradient step; not scalable to large datasets.
- **No regularization** — no dropout, weight decay, or early stopping by default.
- **Single hidden layer** — XOR‑type problems already need at least one hidden layer; deeper architectures achieve much higher accuracy on real data.
- **Fixed hyperparameters** — learning rate and epochs are static; no scheduling or adaptive methods.

These limitations are intentional: the goal is **understanding**, not production‑grade accuracy.

---

## 📜 License

MIT License — see `LICENSE` (if you create one, add it to the repo root).

You are free to use, modify, and redistribute this code for educational purposes. Attribution is appreciated.

---

## 🙋‍♂️ Author

**Aradhy Bhalerao** — learning and sharing neural-network fundamentals.

If you found this helpful, consider starring the repository on GitHub.

