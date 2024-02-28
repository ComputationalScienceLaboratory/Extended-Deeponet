import torch.nn as nn

class ControlNetwork(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=128):
        super(ControlNetwork, self).__init__()
        self.layer = nn.Sequential(
             nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )
    
    def forward(self, x):
        return self.layer(x)
