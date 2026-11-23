import torch
import torch.nn as nn



input_size = 23
hidden_size = 128
policy_output_size = 2

policy_network = nn.Sequential(
    nn.Linear(input_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, policy_output_size),
    nn.Softmax(dim = -1)
)


def get_policy_network():
    return policy_network