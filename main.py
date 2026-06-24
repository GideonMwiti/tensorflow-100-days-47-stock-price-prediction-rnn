import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 47: Stock Price Prediction using RNN")
    print("Goal: Build a SimpleRNN time-series model to predict stock prices")
    print("====================================================\n")

    # Set seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # 1. Generate Synthetic Stock Price Series over 1000 days using Geometric Brownian Motion (GBM)
    num_days = 1000
    S0 = 100.0
    mu = 0.0005      # daily drift return (slight upward trend)
    sigma = 0.015     # daily volatility
    
    t = np.arange(num_days)
    # Wiener process (cumulative sum of normal variables)
    W = np.cumsum(np.random.normal(0, 1.0, num_days))
    # GBM analytical formula: S_t = S_0 * exp((mu - 0.5 * sigma^2) * t + sigma * W_t)
    prices = S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)

    print(f"Generated daily stock price series for {num_days} trading days using GBM.")
    print(f"  Initial Price: ${prices[0]:.2f}")
    print(f"  Min Price:     ${np.min(prices):.2f}")
    print(f"  Max Price:     ${np.max(prices):.2f}")
    print(f"  Final Price:   ${prices[-1]:.2f}\n")

    # 2. Train-Test Split (80% Train, 20% Test)
    split_idx = int(num_days * 0.8)
    train_prices = prices[:split_idx]
    test_prices = prices[split_idx:]

    print(f"Data partitioning:")
    print(f"  Training samples: {len(train_prices)} trading days")
    print(f"  Testing samples:  {len(test_prices)} trading days\n")

    # 3. MinMax Scaling based on Training Set statistics
    min_val = np.min(train_prices)
    max_val = np.max(train_prices)

    def scale(data):
        return (data - min_val) / (max_val - min_val)

    def descale(scaled_data):
        return scaled_data * (max_val - min_val) + min_val

    train_scaled = scale(train_prices)
    test_scaled = scale(test_prices)

    # 4. Create sequences using a sliding lookback window
    def create_sequences(data, lookback=30):
        X, y = [], []
        for i in range(len(data) - lookback):
            X.append(data[i : i + lookback])
            y.append(data[i + lookback])
        # Return reshaped X as [samples, time_steps, features]
        return np.expand_dims(np.array(X), -1), np.array(y)

    lookback_window = 30
    X_train, y_train = create_sequences(train_scaled, lookback_window)
    X_test, y_test = create_sequences(test_scaled, lookback_window)

    print(f"Sequence windows created (Lookback = {lookback_window} days):")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  X_test shape:  {X_test.shape}")
    print(f"  y_test shape:  {y_test.shape}\n")

    # 5. Build Keras SimpleRNN Model
    model = tf.keras.Sequential([
        layers.Input(shape=(lookback_window, 1)),
        layers.SimpleRNN(64, activation="tanh", return_sequences=False, name="rnn_1"),
        layers.Dense(32, activation="relu", name="dense_1"),
        layers.Dense(1, name="output_layer")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )
    model.summary()

    # 6. Model Training
    epochs = 25
    batch_size = 16
    print(f"\nTraining SimpleRNN model (Epochs: {epochs}, Batch Size: {batch_size})...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        shuffle=True,
        verbose=1
    )

    # 7. Evaluate and De-normalize predictions
    predictions_scaled = model.predict(X_test, verbose=0).flatten()
    
    # Transform predictions and targets back to dollar scale
    predictions = descale(predictions_scaled)
    targets = descale(y_test)

    # Calculate errors
    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))
    print(f"\nEvaluation on Unseen Test Set:")
    print(f"  Mean Absolute Error (MAE): ${mae:.4f}")
    print(f"  Root Mean Squared Error (RMSE): ${rmse:.4f}\n")

    # 8. Plot and Save Stock Price Prediction Dashboard
    print("Generating stock price prediction visualization dashboard...")
    fig, (ax_loss, ax_forecast) = plt.subplots(1, 2, figsize=(15, 6))

    # Left Plot: Loss curves
    ax_loss.plot(history.history['loss'], label='Training Loss', color='#e74c3c', linewidth=2)
    ax_loss.plot(history.history['val_loss'], label='Validation Loss', color='#3498db', linewidth=2)
    ax_loss.set_title("SimpleRNN Model MSE Loss Curves", fontsize=11, fontweight="bold", pad=10)
    ax_loss.set_xlabel("Epochs")
    ax_loss.set_ylabel("Loss (MSE)")
    ax_loss.legend(loc="upper right")
    ax_loss.grid(True, linestyle="--", alpha=0.3)

    # Right Plot: Forecast vs Ground Truth over all Test period
    display_t = np.arange(len(targets))

    ax_forecast.plot(display_t, targets, label='True Stock Price', color='#34495e', linewidth=2, zorder=2)
    ax_forecast.plot(display_t, predictions, label='SimpleRNN Forecast', color='#2ecc71', linestyle='--', linewidth=2, zorder=3)
    ax_forecast.set_title("Stock Price Forecast Comparison (Test Period)", fontsize=11, fontweight="bold", pad=10)
    ax_forecast.set_xlabel("Trading Days in Test Period")
    ax_forecast.set_ylabel("Stock Price ($)")
    
    # Print metrics directly on the plot
    metric_text = f"MAE: ${mae:.2f}\nRMSE: ${rmse:.2f}"
    ax_forecast.text(0.05, 0.05, metric_text, transform=ax_forecast.transAxes, fontsize=10,
                     fontweight='bold', bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', alpha=0.8, edgecolor='#ccc'))

    ax_forecast.legend(loc="upper left")
    ax_forecast.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    output_filename = "stock_prediction_results.png"
    plt.savefig(output_filename, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"Success! Results panel saved as '{output_filename}'.")
    print("====================================================")

if __name__ == "__main__":
    main()
