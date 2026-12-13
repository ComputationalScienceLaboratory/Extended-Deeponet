import torch
import torch.nn as nn

class CombiningNetwork(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, *, activation=nn.ReLU):
        super(CombiningNetwork, self).__init__()
        self.hidden1 = nn.Linear(input_size, hidden_size1)
        self.hidden2 = nn.Linear(hidden_size1, hidden_size2)
        self.output = nn.Linear(hidden_size2, output_size)
        self.activation = activation()
    
    def forward(self, x):
        # Existing whole-model checkpoints predate the configurable activation.
        activate = getattr(self, "activation", torch.relu)
        x = activate(self.hidden1(x))
        x = activate(self.hidden2(x))
        
        output = self.output(x) 
        return output
