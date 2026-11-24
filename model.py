import torch
import torch.nn as nn



input_size = 23
hidden_size = 128
action_output_size = 2

policy_network = nn.Sequential(
    nn.Linear(input_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, action_output_size),
    nn.Softmax(dim = -1)
)


def get_input_tensor(state):
    return torch.tensor(state)  #state will be (n, 23) where n is number of examples. n = 1

def get_action(state): #index 0 is UP probability, index 1 is FALL probability
    input_state = get_input_tensor(state)
    actions = policy_network(input_state)
    action = torch.multinomial(actions, num_samples = 1).item()
    if action == 0:
        return True
    return False


    
