from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, Dataset, DataLoader
import torch
import pandas as pd
from torch.utils.data import DataLoader, random_split

def create_dataloader(λ, X, Y, batch_size=32, shuffle=True):
    dataset = TensorDataset(torch.FloatTensor(λ), torch.FloatTensor(X), torch.FloatTensor(Y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

class DeepONetDataset(Dataset):
    def __init__(self, dataset_name):
        control_path = f'./datasets/{dataset_name}/control_input.csv'
        instance_path = f'./datasets/{dataset_name}/instance_input.csv'
        output_path = f'./datasets/{dataset_name}/output.csv'

        self.control_data = pd.read_csv(control_path).values
        self.instance_data = pd.read_csv(instance_path).values
        self.output_data = pd.read_csv(output_path).values

    def __len__(self):
        return len(self.control_data)

    def __getitem__(self, idx):
        λ = torch.tensor(self.control_data[idx], dtype=torch.float32)
        X = torch.tensor(self.instance_data[idx], dtype=torch.float32)
        Y = torch.tensor(self.output_data[idx], dtype=torch.float32)
        return λ, X, Y

def get_data_loader(dataset_name, batch_size=32, shuffle=True):
    dataset = DeepONetDataset(dataset_name)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader

def load_data(dataset_name):
    control_input = pd.read_csv(f'datasets/{dataset_name}/control_input.csv').values
    instance_input = pd.read_csv(f'datasets/{dataset_name}/instance_input.csv').values
    output = pd.read_csv(f'datasets/{dataset_name}/output.csv').values
    return control_input, instance_input, output


def get_train_val_loaders(dataset, batch_size=32, val_split=0.2):
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

def load_split_data(dataset_name, test_size=0.2, val_size=0.1):
    control_input, instance_input, output = load_data(dataset_name)

    λ_train_val, λ_test, X_train_val, X_test, Y_train_val, Y_test = train_test_split(
        control_input, instance_input, output, test_size=test_size, random_state=42)
    
    λ_train, λ_val, X_train, X_val, Y_train, Y_val = train_test_split(
        λ_train_val, X_train_val, Y_train_val, test_size=val_size / (1 - test_size), random_state=42)
    
    return (λ_train, X_train, Y_train), (λ_val, X_val, Y_val), (λ_test, X_test, Y_test)
