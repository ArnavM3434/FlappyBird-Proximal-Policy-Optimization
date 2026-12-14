import torch
import torch.nn as nn
from game import Game


input_size = 23
hidden_size = 128
action_output_size = 2

T = 12 
epochs = 6
N = 8

gamma = 0.97
lambd = 0.95


def get_input_tensor(state):
    return torch.tensor(state, dtype = torch.float32)  #state will be (n, 23) where n is number of examples


def compute_rewards_to_go(trajectory):
    #input is a trajectory: [s0, a0, r0, s1, a1, r1, ... s_T-1, a_T-1, r_T-1, s_T]
    #only the reward is an integer in the trajectory
    #we want the reward to go for states s0, s1, ...s_T
    #so the size of rewards_to_go should be the number of states
    rewards_to_go = []
    rewards_to_go.append(0) #0 is the reward to go for state s_T
    last_index = len(trajectory) - 1
    for i in range(last_index, -1, -1):
        if isinstance(trajectory[i], (int, float)) and not isinstance(trajectory[i], bool):
            rewards_to_go.append(trajectory[i] + gamma * rewards_to_go[-1])

    rewards_to_go.reverse()

    return rewards_to_go

def compute_TD_Residuals(trajectory, value_network):
    #input is a trajectory: [s0, a0, r0, s1, a1, r1, ... s_T-1, a_T-1, r_T-1, s_T]
    td_residuals = [] 
    last_index = len(trajectory) - 1

    #get the values of all the states
    states = []
    for i in range(0, len(trajectory), 3):
        states.append(trajectory[i])

    #input to the value network should be (number_of_states, 23)
    state_values = value_network.get_value(states)
    #state_values has shape (number_of_states, 1)
    states_values_list = state_values.squeeze(-1).tolist() 


    for i in range(0, len(trajectory), 3):
        if i == last_index: #TD Residual for the terminal state is 0, we won't use the value function for this state
            td_residuals.append(0) 
            break
        r_t = trajectory[i + 2]
        #index i maps to i/3 in states_values_list
        states_values_list_index = i // 3
        value_s_t = states_values_list[states_values_list_index]
        values_s_t_plus_one = states_values_list[states_values_list_index + 1]
        td_residuals.append(r_t + gamma * values_s_t_plus_one - value_s_t)

        
    return td_residuals


def compute_advantages(td_residuals):
    advantages = []
    last_index = len(td_residuals) - 1
    for i in range(last_index, -1, -1):
        if i == last_index:
            advantages.append(td_residuals[i])
            continue
        advantages.append(td_residuals[i] + (gamma * lambd) * advantages[-1])

    advantages.reverse()

    return advantages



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
        self.policy_network.eval()
        input_state = get_input_tensor(state)
        with torch.inference_mode():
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
        self.value_network.eval()
        input_state = get_input_tensor(state)
        with torch.inference_mode():
            value = self.value_network(input_state) #shape is (n, 1)
        return value
       
def main():
    policy_network_old = PolicyModel()
    value_network_old = ValueModel()

    while True:
        for i in range (0, N):
            game = Game(True, policy_network_old)
            game.run()
            trajectory_i = game.trajectory
            rewards_to_go = compute_rewards_to_go(trajectory_i)
            td_residuals = compute_TD_Residuals(trajectory_i, value_network_old)
            advantages = compute_advantages(td_residuals)

  

        



if __name__ == "__main__":
    main()
    
