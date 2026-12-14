# Flappy Bird PPO

`python model.py` trains. `python plot_mean_reward.py` plots `mean_reward.log` while that is running.

The board is 16 by 16. The bird stays in column 5 and the pipes move left.

## State, action, reward

The state is 23 numbers. The first is the bird's row. The rest are pairs for columns 5 through 15: the bottom of the top pipe, then the top of the bottom pipe. A column with no pipe is -1 and 16.

Example state: [8.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, -1.0, 16.0, 4.0, 9.0]

The action is up or fall.

Each action gets reward 1. The episode ends when the bird hits a pipe or goes off the top or bottom. There is no separate penalty for dying. The number drawn on the screen is pipes passed, and that is not the training reward.

## PPO and GAE

Each update is 8 episodes. Advantages are GAE with gamma 0.97 and lambda 0.95. A normal step is `r + gamma * V(s') - V(s)`. The step that ends the episode is `r - V(s)`, and the terminal state itself has advantage 0. The value network is fit to discounted reward-to-go.

The policy update is the clipped surrogate, epsilon 0.2, for 12 passes over the full batch. The ratio is the new action probability divided by the old one.

## Todo

- Roll out the 8 episodes on different threads. Doing them one after another is slow.
- Make epsilon smaller. Training is unstable.
- Episodes are getting long. Start training on later timesteps only, or switch to minibatch updates.
