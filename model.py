import torch
import torch.nn as nn
from game import Game
import copy
from huggingface_hub import hf_hub_download
import sys



input_size = 23
hidden_size = 128
action_output_size = 2

epochs = 12
N = 8 #num_rollouts

epsilon = 0.2
adam_lr = 1e-3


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
        if i + 3 == last_index:
            td_residuals.append(r_t - value_s_t)
        else:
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


def optimize_policy(current_policy_network, policy_network_old, timestep_tuples):
    current_policy_network.policy_network.train()
    policy_network_old.policy_network.eval()
    optimizer = torch.optim.Adam(current_policy_network.policy_network.parameters(), lr = adam_lr)
    num_examples = float(len(timestep_tuples))
    for epoch in range(epochs):
        optimizer.zero_grad()
        objective = 0.0
        states = []
        for tuple in timestep_tuples:
            state = tuple[0]
            action = tuple[1]
            advantage = tuple[2]
            current_prob = current_policy_network.get_action_prob(state, action)
            with torch.no_grad():
                old_prob = policy_network_old.get_action_prob(state, action)
            ratio = current_prob / old_prob
            clipped_ratio = torch.clamp(ratio, 1 - epsilon, 1 + epsilon)
            objective_contribution = torch.min(ratio * advantage, clipped_ratio * advantage)
            objective_contribution = objective_contribution / num_examples
            objective = objective + objective_contribution

        loss = -objective
        loss.backward()
        optimizer.step()

    return current_policy_network

def optimize_value(value_network_old, value_tuples):
    value_network_old.value_network.train()
    optimizer = torch.optim.Adam(value_network_old.value_network.parameters(), lr = adam_lr)
    num_examples = float(len(value_tuples))
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = 0.0
        states = []
        for tuple in value_tuples:
            state = tuple[0]
            value = tuple[1]
            prediction = value_network_old.get_value_train(state)
            loss_contribution = (prediction - value) ** 2 / num_examples
            loss = loss + loss_contribution

        loss.backward()
        optimizer.step()

    return value_network_old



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

    def get_action_prob(self, state, action):
        input_state = get_input_tensor(state)
        actions = self.policy_network(input_state)
        if action == True: #get UP probability
            return actions[0]
        else: 
            return actions[1]
        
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

    def get_value_train(self, state): #state is shape (n, 23) where n is the number of states
        input_state = get_input_tensor(state)
        value = self.value_network(input_state) #shape is (n, 1)
        return value[0]
    
        
    
       
def main():

    mode = sys.argv[1]
    if mode == "trained_agent":
        path = hf_hub_download("ArnavM3434/flappy-bird-ppo", "best_current_policy.pt")
        policy = PolicyModel()
        policy.policy_network.load_state_dict(torch.load(path, weights_only = True))
        while True:
            game = Game(True, policy)
            game.run() 

    elif mode == "user":
        while True:
            game = Game(False, None)
            game.run()
    
    policy_network_old = PolicyModel()
    value_network_old = ValueModel()
    training_loop = 0
    while True:
        print(f"Training loop {training_loop}")
        training_loop += 1
        mean_reward = 0.0
        timestep_tuples = [] #list of (st, at, At) across all timesteps and episodes, used to construct the objective
        value_tuples = [] #list of (st, Rt where Rt is reward to go) across all timesteps and episodes, used to train the value function
        for i in range (0, N):
            game = Game(True, policy_network_old)
            game.run()
            trajectory_i = game.trajectory
            rewards_to_go = compute_rewards_to_go(trajectory_i)
            td_residuals = compute_TD_Residuals(trajectory_i, value_network_old)
            advantages = compute_advantages(td_residuals)
            mean_reward += (len(trajectory_i) // 3) / float(N)
            for j in range(0, len(advantages)):
                trajectory_index = j * 3 #gives the index of s_t in the trajectory
                timestep_tuple = []
                if trajectory_index + 1 < len(trajectory_i): #we are skipping the terminal state, since it has no action at that timestep
                    timestep_tuple.append(trajectory_i[trajectory_index])
                    timestep_tuple.append(trajectory_i[trajectory_index + 1])
                    timestep_tuple.append(advantages[j])
                    timestep_tuples.append(timestep_tuple)

            for j in range(0, len(rewards_to_go)):
                trajectory_index = j * 3 #gives the index of s_t in the trajectory
                value_tuple = []
                value_tuple.append(trajectory_i[trajectory_index])
                value_tuple.append(rewards_to_go[j])
                value_tuples.append(value_tuple)

        open("mean_reward.log", "a").write(f"{mean_reward}\n")
        current_policy_network = copy.deepcopy(policy_network_old)
        policy_network_old = optimize_policy(current_policy_network, policy_network_old, timestep_tuples)
        value_network_old = optimize_value(value_network_old, value_tuples)
        torch.save(policy_network_old.policy_network.state_dict(), "policy.pt")

    
if __name__ == "__main__":
    main()
    
