import torch
import torch.nn as nn

class TargetNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(TargetNetwork, self).__init__()
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.hidden_layer = nn.Linear(hidden_size, output_size)  # Assuming one hidden layer for simplicity
        self.activation = nn.Sigmoid()
    
    def forward(self, x, cn_output):
        x = self.input_layer(x)
        x = x * cn_output  # Element-wise multiplication after the input layer
        x = self.activation(x)
        
        x = self.hidden_layer(x)
        x = x * cn_output # uncomment to multiply hidden layers of cn as well 
        return x
