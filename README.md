# -Lab-1.3-Training-Deep-Models-Losses-Optimizers-
This README details the exploration of various training strategies for Deep Learning models using PyTorch. We compare different **Loss Functions** and **Optimization Algorithms** to understand how they impact convergence and final accuracy on the FashionMNIST dataset.

---

While earlier labs focused on the mechanics of a single layer, this lab introduces a **Multi-Layer Perceptron (MLP)** and experiments with the "hyperparameters" that dictate how a model learns.

### 🏗️ Model Architecture: MLP
Unlike a simple linear classifier, this model includes a hidden layer to capture more complex patterns:
* **Input Layer:** 784 neurons ($28 \times 28$ pixels).
* **Hidden Layer:** 256 neurons with **ReLU** activation.
* **Output Layer:** 10 neurons (logits for each class).

---

## 🧪 Experiment 1: Loss Function Comparison
We compare the two most common ways to calculate error in classification tasks:

| Loss Function | Approach | Best For |
| :--- | :--- | :--- |
| **Cross-Entropy (CE)** | Measures the difference between two probability distributions. | Classification (Standard) |
| **Mean Squared Error (MSE)** | Measures the squared distance between prediction and one-hot target. | Regression (Less ideal for class labels) |

**Key Finding:** Cross-Entropy generally converges faster and achieves higher accuracy for classification because its gradient is more informative when the model is "confidently wrong."

---

## ⚡ Experiment 2: Optimizer Showdown
The optimizer determines how we update weights based on the loss gradient. We compare three distinct methods:

1.  **SGD (Stochastic Gradient Descent):** Updates weights using a fixed step. Reliable but can be slow.
2.  **Momentum:** Adds a "velocity" component to SGD, helping the model accelerate through flat regions of the loss landscape and dampening oscillations.
3.  **Adam (Adaptive Moment Estimation):** Computes individual adaptive learning rates for different parameters. Often the "go-to" optimizer for modern deep learning.

---

## 📉 Experiment 3: Learning Rate Scheduling
Even the best optimizer can fail if the learning rate ($LR$) is static. This lab implements a **StepLR Scheduler**:
* **Initial LR:** $0.1$
* **Mechanism:** Every 3 epochs, the learning rate is multiplied by $\gamma = 0.1$.
* **Purpose:** Start with large steps to cover ground quickly, then "fine-tune" with smaller steps as the model nears the global minimum.

---

## 📊 Summary of Implementation
* **Framework:** PyTorch (`nn.Module`, `torch.optim`)
* **One-Hot Encoding:** Manually implemented for the MSE experiment to match target shapes.
* **Metrics:** Accuracy calculation performed on the 10,000-image test set.
* **Results:** Highlights how Adam and Momentum typically outperform standard SGD in reaching higher accuracy within fewer epochs.

---

## 🛠️ How to Use
The code is modularized into a `run()` function, allowing you to easily swap out optimizers or loss functions to test your own hypotheses. 

> **Pro-Tip:** Watch how the loss values behave in the `LR-Scheduler` logs—notice the stability increase after the learning rate drops!
