import torch
import torch.nn as nn
import torch.optim as optim
from models.control_network import ControlNetwork
from models.target_network import TargetNetwork
from models.deeponet import DeepONet
from models.deeponet import DeepONetV2
from models.base_network import BaseModel
from utils.data_loader import create_dataloader, get_data_loader, load_split_data
from utils.data_loader import load_data
import matplotlib.pyplot as plt
import datetime

def train_base_model(dataset_name, epochs, lr, batch_size=32):
    data_loader = get_data_loader(dataset_name, batch_size=batch_size)
    epoch_losses = []

    first_batch = next(iter(data_loader))
    λ, X, Y = first_batch
    input_size = λ.shape[1] + X.shape[1]  # Concatenate λ and X
    output_size = Y.shape[1]
    hidden_size = 128 

    model = BaseModel(input_size, hidden_size, output_size)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for λ_batch, X_batch, Y_batch in data_loader:
            optimizer.zero_grad()
            predictions = model(λ_batch, X_batch)
            loss = criterion(predictions, Y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(data_loader)
        epoch_losses.append(avg_loss)
        print(f'Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss}')
    
    return epoch_losses

def train_control(dataset_name, epochs, lr):
    λ, X, Y = load_data(dataset_name)
    epoch_losses = []
    # Dynamically adjust sizes
    cn_input_size = λ.shape[1]
    tn_input_size = X.shape[1] 
    output_size = Y.shape[1]
    hidden_size = 128  

    # Initialize models with adjusted sizes
    cn = ControlNetwork(cn_input_size, tn_input_size)  # Ensure cn's output_size matches tn's input_size if they're directly connected
    tn = TargetNetwork(tn_input_size, hidden_size, output_size) 

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer_cn = optim.Adam(cn.parameters(), lr=lr)
    optimizer_tn = optim.Adam(tn.parameters(), lr=lr)
    
    for epoch in range(epochs):
        epoch_loss = 0
        for i in range(len(X)):
            λ_tensor = torch.FloatTensor(λ[i:i+1])  
            # λ_tensor = torch.FloatTensor(np.array(λ[i:i+1]))

            X_tensor = torch.FloatTensor([X[i]])
            Y_tensor = torch.FloatTensor([Y[i]])
            
            # Forward pass CN
            cn_output = cn(λ_tensor)

            # Forward pass TN with cn_output as an additional argument
            tn_output = tn(X_tensor, cn_output)

            loss = criterion(tn_output, Y_tensor)
            epoch_loss += loss.item()
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
            
            # Backward and optimize
            optimizer_cn.zero_grad()
            optimizer_tn.zero_grad()
            loss.backward()
            optimizer_cn.step()
            optimizer_tn.step()
        epoch_losses.append(epoch_loss / len(X))
    return epoch_losses
    
def train_deeponaive(model, data_loader, optimizer, criterion, epochs):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for λ, X, Y in data_loader:
            optimizer.zero_grad()
            predictions = model(λ, X)
            loss = criterion(predictions, Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(data_loader)}')

def train_deeponetv2(dataset_name, epochs, lr, batch_size=32):
    data_loader = get_data_loader(dataset_name, batch_size)
    epoch_losses = []
    first_batch = next(iter(data_loader))
    λ, X, Y = first_batch
    cn_input_size = λ.shape[1]
    tn_input_size = X.shape[1]
    output_size = Y.shape[1]

    branch_output_size = 16 
    trunk_output_size = 16  
    combining_output_size = output_size  

    model = DeepONetV2(cn_input_size, tn_input_size, branch_output_size, trunk_output_size, combining_output_size)

    return model_training(epochs, lr, data_loader, epoch_losses, model)

def train_deeponet(dataset_name, epochs, lr, batch_size=32):
    data_loader = get_data_loader(dataset_name, batch_size)
    epoch_losses = []
    first_batch = next(iter(data_loader))
    λ, X, Y = first_batch
    cn_input_size = λ.shape[1]
    tn_input_size = X.shape[1]
    output_size = Y.shape[1]

    branch_output_size = 16
    trunk_output_size = 16  
    combining_output_size = output_size  

    model = DeepONet(cn_input_size, tn_input_size, branch_output_size, trunk_output_size, combining_output_size)
    return model_training(epochs, lr, data_loader, epoch_losses, model)

def model_training(epochs, lr, data_loader, epoch_losses, model):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for λ_batch, X_batch, Y_batch in data_loader:
            optimizer.zero_grad()
            predictions = model(λ_batch, X_batch)
            loss = criterion(predictions, Y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(data_loader)
        epoch_losses.append(avg_loss) 
        print(f'Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss}')
    return epoch_losses
 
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

def test_model(model, test_loader):
    criterion = nn.MSELoss()
    model.eval()
    total_test_loss = 0
    with torch.no_grad():
        for λ_batch, X_batch, Y_batch in test_loader:
            predictions = model(λ_batch, X_batch)
            test_loss = criterion(predictions, Y_batch)
            total_test_loss += test_loss.item()
    avg_test_loss = total_test_loss / len(test_loader)
    print(f'Test Loss: {avg_test_loss}')
    return avg_test_loss

def plot(labels, values):
    plt.figure(figsize=(10, 6))
    plt.title('Average Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    markers = ['x', 'o', '^', 's', 'p', 'h', 'D', 'v', '<', '>', 'd', '*']
    for i in range(len(labels)):
        plt.plot(range(1, epochs+1), values[i], label=labels[i], marker=markers[i])
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'./plots/plot_ds-{dataset_name}_ep-{epochs}_lr-{lr}_bs-{batch_size}_{timestamp}.png')
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.title('Average Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    markers = ['x', 'o', '^', 's', 'p', 'h', 'D', 'v', '<', '>', 'd', '*']
    for i in range(len(labels)):
        plt.plot(range(1, epochs+1), values[i], label=labels[i], marker=markers[i])
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'./plots/plot_ds-{dataset_name}_ep-{epochs}_lr-{lr}_bs-{batch_size}_{timestamp}.png')
    plt.show()


if __name__ == "__main__":
    dataset_name = 'sin_dataset'  
    epochs = 2
    lr = 0.00005
    batch_size = 256  
    (λ_train, X_train, Y_train), (λ_val, X_val, Y_val), (λ_test, X_test, Y_test) = load_split_data(dataset_name)
    train_loader = create_dataloader(λ_train, X_train, Y_train, batch_size)
    val_loader = create_dataloader(λ_val, X_val, Y_val, batch_size, shuffle=False)
    test_loader = create_dataloader(λ_test, X_test, Y_test, batch_size, shuffle=False)
    
    model_deeponetv2 = DeepONetV2(λ_train.shape[1], X_train.shape[1], 16, 16, Y_train.shape[1])
    model_deeponet = DeepONet(λ_train.shape[1], X_train.shape[1], 16, 16, Y_train.shape[1])
    model_base = BaseModel(λ_train.shape[1] + X_train.shape[1], 128, Y_train.shape[1])
    
    # # losses_control = train_control(dataset_name, epochs, lr)
    # losses_deeponetv2 = train_deeponetv2(dataset_name, epochs, lr, batch_size)
    # losses_deeponet = train_deeponet(dataset_name, epochs, lr, batch_size)
    # losses_base_model = train_base_model(dataset_name, epochs, lr, batch_size)
    
    train_losses_deeponetv2, val_losses_deeponetv2 = model_training_with_validation(model_deeponetv2, train_loader, val_loader, epochs, lr)
    test_loss_deeponetv2 = test_model(model_deeponetv2, test_loader)

    train_losses_deeponet, val_losses_deeponet = model_training_with_validation(model_deeponet, train_loader, val_loader, epochs, lr)
    test_loss_deeponet = test_model(model_deeponet, test_loader)

    train_losses_base_model, val_losses_base_model = model_training_with_validation(model_base, train_loader, val_loader, epochs, lr)
    test_loss_base_model = test_model(model_base, test_loader)


    labels = ['DeepONetV2', 'DeepONet', 'Base Model']
    values = [[train_losses_deeponetv2, test_loss_deeponetv2],  [train_losses_deeponet, test_loss_deeponet], [train_losses_base_model, test_loss_base_model]]

    plot(labels, values)