import torch
import torch.nn as nn
import torch.nn.functional as F

class TernaryOperation(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(TernaryOperation, self).__init__()
        self.hidden1 = nn.Linear(input_size, hidden_size1)
        self.hidden2 = nn.Linear(hidden_size1, hidden_size2)
        self.output = nn.Linear(hidden_size2, output_size)
    
    def forward(self, x):
        # x = torch.sign(x)
        
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        
        output = self.output(x) 
        return output