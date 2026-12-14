import matplotlib.pyplot as plt
from pathlib import Path

log_path = Path(__file__).with_name("mean_reward.log")

plt.ion()
fig, ax = plt.subplots()
(line,) = ax.plot([], [], label="mean reward")
(average_line,) = ax.plot([], [], label="running average")
ax.set_xlabel("iteration")
ax.set_ylabel("mean reward")
ax.legend()
fig.tight_layout()

previous = None
while plt.fignum_exists(fig.number):
    rewards = []
    if log_path.exists():
        for raw in log_path.read_text().splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rewards.append(float(raw))
            except ValueError:
                continue
    if rewards != previous:
        total = 0.0
        running = []
        for i, reward in enumerate(rewards, start=1):
            total += reward
            running.append(total / i)
        line.set_data(range(len(rewards)), rewards)
        average_line.set_data(range(len(running)), running)
        ax.relim()
        ax.autoscale_view()
        if len(rewards) == 1:
            ax.set_xlim(-0.5, 0.5)
        fig.canvas.draw_idle()
        previous = list(rewards)
    plt.pause(1)
