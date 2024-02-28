import numpy as np
import pandas as pd
import os

def generate_dataset(f, x_ranges, lambda_ranges, num_samples=1000):
    """
    Generates dataset based on the provided function f, instance parameter ranges, and control parameter ranges.
    
    Parameters:
    - f: A function that accepts two numpy arrays: X (instance parameters) and Lambda (control parameters), and returns Y (output).
    - x_ranges: A tuple of tuples specifying the min and max values for each instance parameter.
    - lambda_ranges: A tuple of tuples specifying the min and max values for each control parameter.
    - num_samples: Number of samples to generate.
    
    Returns:
    - X, Lambda, Y: Generated datasets as numpy arrays.
    """
    # Generate instance and control parameters
    X = np.random.uniform(*zip(*x_ranges), (num_samples, len(x_ranges)))
    Lambda = np.random.uniform(*zip(*lambda_ranges), (num_samples, len(lambda_ranges)))
    
    # Compute output
    Y = np.array([f(X[i], Lambda[i]) for i in range(num_samples)])
    
    return X, Lambda, Y

def save_dataset(dataset_name, X, Lambda, Y, x_names, lambda_names, y_names):
    """
    Saves the generated datasets to CSV files under the specified dataset name.
    
    Parameters:
    - dataset_name: The name of the dataset directory.
    - X, Lambda, Y: Datasets to save.
    - x_names, lambda_names, y_names: Column names for the datasets.
    """
    dataset_path = f'../datasets/{dataset_name}'
    os.makedirs(dataset_path, exist_ok=True)
    
    pd.DataFrame(X, columns=x_names).to_csv(f'{dataset_path}/instance_input.csv', index=False)
    pd.DataFrame(Lambda, columns=lambda_names).to_csv(f'{dataset_path}/control_input.csv', index=False)
    pd.DataFrame(Y, columns=y_names).to_csv(f'{dataset_path}/output.csv', index=False)

def sin3_function(X, Lambda):
    λ1, λ2, λ3 = Lambda
    x = X
    return np.sin(λ1 * np.pi + λ2 * x) + λ3

def lorenz63_function(X, Lambda, dt=0.01):
    """
    Simulates one step of the Lorenz 63 model.

    Parameters:
    - X: Array containing the instance parameters [x, y, z].
    - Lambda: Array containing the control parameter [rho].
    - dt: Time step for simulation.

    Returns:
    - Array containing the next state [x_next, y_next, z_next].
    """
    x, y, z = X
    rho = Lambda[0]
    
    # Lorenz 63 differential equations
    sigma = 10
    beta = 8/3
    
    x_dot = sigma * (y - x)
    y_dot = x * (rho - z) - y
    z_dot = x * y - beta * z

    # Calculate the next state
    x_next = x + x_dot * dt
    y_next = y + y_dot * dt
    z_next = z + z_dot * dt

    return np.array([x_next, y_next, z_next])

def generate_lorenz63_dataset(f, x_ranges, lambda_ranges, dt=0.01, num_samples=1000):
    """
    Specialized dataset generation for Lorenz 63 model.
    """
    X = np.random.uniform(*zip(*x_ranges), (num_samples, len(x_ranges)))
    Lambda = np.random.uniform(*zip(*lambda_ranges), (num_samples, len(lambda_ranges)))
    
    # Adjusting for the Lorenz 63 function call
    Y = np.array([f(X[i], Lambda[i], dt) for i in range(num_samples)])
    
    return X, Lambda, Y


num_samples = 1000000

x_names = ["x", "y", "z"]
x_ranges = ((-20, 20), (-20, 20), (-20, 20)) 
lambda_names = ["ρ"]
lambda_ranges = ((20, 30),) 
y_names = ["x_next", "y_next", "z_next"]
dt = 0.001  # Time step
dataset_name = "lorenz63_dataset"

X, Lambda, Y = generate_lorenz63_dataset(lorenz63_function, x_ranges, lambda_ranges, dt, num_samples)
save_dataset(dataset_name, X, Lambda, Y, x_names, lambda_names, y_names)

x_names = ["x",]
x_ranges = ((-5,5),)
lambda_names = ["λ1", "λ2", "λ3"]
lambda_ranges = ((-1/2,1/2),(-5,5),(-2,2)) 
y_names = ["y"]
dataset_name = "sin_dataset"

X, Lambda, Y = generate_dataset(sin3_function, x_ranges, lambda_ranges, num_samples)
save_dataset(dataset_name, X, Lambda, Y, x_names, lambda_names, y_names)
