import torch.nn as nn

class BranchNetwork(nn.Module):
    def __init__(self, input_size, output_size, hidden_size=128, *, activation=nn.ReLU):
        super(BranchNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            activation(),
            nn.Linear(hidden_size, hidden_size),
            activation(),
            nn.Linear(hidden_size, output_size),
        )
    
    def forward(self, x):
        return self.network(x)
