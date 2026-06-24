# Project 47: Stock Price Prediction using RNN

This project implements a stock price prediction model utilizing a Simple Recurrent Neural Network (RNN) in TensorFlow 2. The pipeline simulates daily closing prices using a stochastic Geometric Brownian Motion (GBM) process, structures sequences using a sliding lookback window, trains the network to predict future closing prices, and evaluates the results.

---

## Conceptual & Mathematical Overview

### 1. Geometric Brownian Motion (GBM) Stock Simulation
Geometric Brownian Motion is the standard continuous-time stochastic process used to model financial asset prices (e.g. in the Black-Scholes model). The stock price $S_t$ satisfies the stochastic differential equation (SDE):
$$dS_t = \mu S_t dt + \sigma S_t dW_t$$

By applying Itô's Lemma, we find the closed-form analytical solution:
$$S_t = S_0 \exp\left( \left(\mu - \frac{1}{2}\sigma^2\right) t + \sigma W_t \right)$$

For discrete daily trading steps ($\Delta t = 1$ day):
$$S_t = S_{t-1} \exp\left( \left(\mu - \frac{1}{2}\sigma^2\right) + \sigma \epsilon_t \right)$$
Where:
- $S_0$ is the initial stock price (e.g., $100.0$).
- $\mu$ is the expected daily return drift (e.g., $0.0005$).
- $\sigma$ is the daily asset volatility (e.g., $0.015$).
- $\epsilon_t \sim \mathcal{N}(0, 1)$ represents the random price shock at day $t$.

### 2. Simple Recurrent Neural Network (RNN) Cell
Unlike LSTMs which contain memory gates, a simple recurrent neural network (SimpleRNN) cell maintains a single hidden state $h_t$ that is updated at each step $t$:
$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$

Where:
- $x_t$ is the input vector at time step $t$ (e.g., normalized stock price).
- $h_{t-1}$ is the recurrent hidden state of the previous time step.
- $W_{xh}$ is the input-to-hidden weight matrix.
- $W_{hh}$ is the hidden-to-hidden transition weight matrix.
- $b_h$ is the hidden state bias vector.
- $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ limits hidden activations to range $[-1, 1]$.

---

## File Structure

- **[main.py](file:///c:/Users/Dart%20Technologies/OneDrive/Desktop/tensorflow_100_projects/47_stock_price_prediction_rnn/main.py)**: Python script:
  - Simulates the stock price closing series via Geometric Brownian Motion.
  - Applies MinMax normalization and sequence window partitioning (lookback window = 30).
  - Builds, trains (Adam, MSE loss, 25 epochs), and validates the Keras SimpleRNN model.
  - De-normalizes predictions and evaluates errors (MAE & RMSE).
  - Plots loss curves and de-normalized test predictions `stock_prediction_results.png`.
- **[README.md](file:///c:/Users/Dart%20Technologies/OneDrive/Desktop/tensorflow_100_projects/47_stock_price_prediction_rnn/README.md)**: Conceptual guide and mathematical details.
- **[.gitignore](file:///c:/Users/Dart%20Technologies/OneDrive/Desktop/tensorflow_100_projects/47_stock_price_prediction_rnn/.gitignore)**: standard gitignore configurations.

---

## Installation & Running

Ensure the environment has TensorFlow 2.x and Matplotlib:
```powershell
pip install tensorflow matplotlib numpy
```

Run the pipeline:
```powershell
python main.py
```

---

## Results

Upon execution, the script trains the SimpleRNN model and outputs the following dashboard:

![Stock Price Prediction Results](stock_prediction_results.png)

