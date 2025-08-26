import torch
import torch.nn as nn
from .branch_network import BranchNetwork
from .trunk_network import TrunkNetwork
from .ternary_network import CombiningNetwork

class DeepONetV2(nn.Module):
    def __init__(self, branch_input_size, trunk_input_size, branch_output_size, trunk_output_size, output_size):
        super(DeepONetV2, self).__init__()
        self.branch_net = BranchNetwork(input_size=branch_input_size, output_size=branch_output_size)
        self.trunk_net = TrunkNetwork(input_size=trunk_input_size, output_size=trunk_output_size)
        self.combining_layer = CombiningNetwork(branch_output_size + trunk_output_size, hidden_size1 = 128, hidden_size2 = 128, output_size=output_size)

    def forward(self, λ, X):
        branch_output = self.branch_net(λ)
        trunk_output = self.trunk_net(X)
        combined = torch.cat((branch_output, trunk_output), dim=1)
        output = self.combining_layer(combined)
        return output

class DeepONet(nn.Module):
    def __init__(self, branch_input_size, trunk_input_size, branch_output_size, trunk_output_size, output_size):
        super(DeepONet, self).__init__()
        self.branch_net = BranchNetwork(input_size=branch_input_size, output_size=branch_output_size)
        self.trunk_net = TrunkNetwork(input_size=trunk_input_size, output_size=trunk_output_size)
        self.combining_layer = nn.Linear(branch_output_size + trunk_output_size, output_size)

    def forward(self, λ, X):
        branch_output = self.branch_net(λ)
        trunk_output = self.trunk_net(X)
        combined = torch.cat((branch_output, trunk_output), dim=1)
        output = self.combining_layer(combined)
        return output