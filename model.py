import torch
import torch.nn as nn
from game import Game


input_size = 23
hidden_size = 128
action_output_size = 2


def get_input_tensor(state):
    return torch.tensor(state)  #state will be (n, 23) where n is number of examples. n = 1




class PolicyModel:
    def __init__(self):
        self.policy_network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_output_size),
            nn.Softmax(dim = -1)
        )

    

    def get_action(self, state): #index 0 is UP probability, index 1 is FALL probability
        input_state = get_input_tensor(state)
        actions = self.policy_network(input_state)
        action = torch.multinomial(actions, num_samples = 1).item()
        if action == 0:
            return True
        return False
        
class ValueModel:
    def __init__(self):
        self.value_network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    
    def get_value(self, state): #state is shape (n, 23) where n is the number of states
        input_state = get_input_tensor(state)
        value = self.value_network(input_state) #shape is (n, 1)
       
def main():
    # policy_network = PolicyModel()
    # value_network = ValueModel()
    
    policy = PolicyModel()
    game = Game(True, policy)
    game.run()




if __name__ == "__main__":
    main()
    
