import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from models.deeponet import DeepONetV2, ResidualEDeepONet
from utils.data_loader import create_dataloader, load_split_data
import matplotlib.pyplot as plt
import datetime

def model_training_with_validation(model, train_loader, val_loader, epochs, lr):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    epoch_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for λ_batch, X_batch, Y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(λ_batch, X_batch)
            loss = criterion(predictions, Y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        epoch_losses.append(total_loss / len(train_loader))

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for λ_batch, X_batch, Y_batch in val_loader:
                predictions = model(λ_batch, X_batch)
                val_loss = criterion(predictions, Y_batch)
                total_val_loss += val_loss.item()
        val_losses.append(total_val_loss / len(val_loader))

        print(f'Epoch {epoch+1}/{epochs}, Training Loss: {epoch_losses[-1]}, Validation Loss: {val_losses[-1]}')
    
    return epoch_losses, val_losses

def test_ensemble(ensemble, test_loader):
    criterion = nn.MSELoss()
    for model in ensemble:
        model.eval()

    total_test_loss = 0
    total_uncertainty = 0

    with torch.no_grad():
        for λ_batch, X_batch, Y_batch in test_loader:
            # Get predictions from all models in the ensemble
            predictions = [model(λ_batch, X_batch) for model in ensemble]
            predictions = torch.stack(predictions)

            # Compute mean and standard deviation
            mean_prediction = torch.mean(predictions, dim=0)
            std_prediction = torch.std(predictions, dim=0)

            # Calculate loss
            test_loss = criterion(mean_prediction, Y_batch)
            total_test_loss += test_loss.item()

            # Calculate uncertainty
            total_uncertainty += torch.mean(std_prediction).item()

    avg_test_loss = total_test_loss / len(test_loader)
    avg_uncertainty = total_uncertainty / len(test_loader)

    print(f'Test Loss: {avg_test_loss}, Average Uncertainty: {avg_uncertainty}')
    return avg_test_loss, avg_uncertainty

def plot_uncertainty(ensemble, test_loader, dataset_name, epochs, lr, batch_size):
    for model in ensemble:
        model.eval()

    # Get a batch of test data
    λ_batch, X_batch, Y_batch = next(iter(test_loader))

    with torch.no_grad():
        # Get predictions from all models in the ensemble
        predictions = [model(λ_batch, X_batch) for model in ensemble]
        predictions = torch.stack(predictions)

        # Compute mean and standard deviation
        mean_prediction = torch.mean(predictions, dim=0)
        std_prediction = torch.std(predictions, dim=0)

    # For plotting, we need to sort the values by X
    # This is mainly for the sin_dataset, which has a 1D X
    if X_batch.shape[1] == 1 and Y_batch.shape[1] == 1:
        X_batch_1d = X_batch[:, 0]
        Y_batch_1d = Y_batch[:, 0]
        mean_prediction_1d = mean_prediction[:, 0]
        std_prediction_1d = std_prediction[:, 0]

        # Sort by X values
        sorted_indices = torch.argsort(X_batch_1d)
        X_sorted = X_batch_1d[sorted_indices]
        Y_sorted = Y_batch_1d[sorted_indices]
        mean_sorted = mean_prediction_1d[sorted_indices]
        std_sorted = std_prediction_1d[sorted_indices]

        plt.figure(figsize=(10, 6))
        # Plot true values
        plt.scatter(X_sorted.cpu().numpy(), Y_sorted.cpu().numpy(), label='True Values', color='black', s=10)
        # Plot mean prediction
        plt.plot(X_sorted.cpu().numpy(), mean_sorted.cpu().numpy(), label='Mean Prediction', color='red')
        # Plot uncertainty bounds
        plt.fill_between(X_sorted.cpu().numpy(),
                         (mean_sorted - 2 * std_sorted).cpu().numpy(),
                         (mean_sorted + 2 * std_sorted).cpu().numpy(),
                         color='red', alpha=0.2, label='Uncertainty (±2 std)')

        plt.title(f'Uncertainty Quantification for {dataset_name}')
        plt.xlabel('Input (X)')
        plt.ylabel('Output (Y)')
        plt.legend()
        plt.grid(True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_dir = Path("plots")
        plot_dir.mkdir(exist_ok=True)
        plt.savefig(plot_dir / f'uncertainty_plot_ds-{dataset_name}_ep-{epochs}_lr-{lr}_bs-{batch_size}_{timestamp}.png')
        plt.show()
    else:
        print("The uncertainty plot requires a scalar coordinate and a scalar target.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate an E-DeepONet ensemble.")
    parser.add_argument("--fusion", choices=("mlp", "residual"), default="mlp",
                        help="Use MLP fusion or a dot product with a zero-initialized MLP correction.")
    parser.add_argument("--dataset", default="sin_dataset", help="Dataset directory under datasets/.")
    args = parser.parse_args()
    dataset_name = args.dataset
    epochs = 2
    lr = 0.00005
    batch_size = 256
    ensemble_size = 5

    (λ_train, X_train, Y_train), (λ_val, X_val, Y_val), (λ_test, X_test, Y_test) = load_split_data(dataset_name)
    train_loader = create_dataloader(λ_train, X_train, Y_train, batch_size)
    val_loader = create_dataloader(λ_val, X_val, Y_val, batch_size, shuffle=False)
    test_loader = create_dataloader(λ_test, X_test, Y_test, batch_size, shuffle=False)

    # Create the ensemble
    if args.fusion == "residual":
        ensemble = [
            ResidualEDeepONet(λ_train.shape[1], X_train.shape[1], 16, Y_train.shape[1])
            for _ in range(ensemble_size)
        ]
    else:
        ensemble = [
            DeepONetV2(λ_train.shape[1], X_train.shape[1], 16, 16, Y_train.shape[1])
            for _ in range(ensemble_size)
        ]

    # Train the ensemble
    for i, model in enumerate(ensemble):
        print(f"Training model {i+1}/{ensemble_size} of the ensemble...")
        model_training_with_validation(model, train_loader, val_loader, epochs, lr)

    # Test the ensemble
    test_loss, test_uncertainty = test_ensemble(ensemble, test_loader)

    # Plot uncertainty
    plot_uncertainty(ensemble, test_loader, dataset_name, epochs, lr, batch_size)

