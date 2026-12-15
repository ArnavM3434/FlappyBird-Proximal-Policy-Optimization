import shutil
import time
from pathlib import Path

root = Path(__file__).parent
log_path = root / "mean_reward.log"
policy_path = root / "policy.pt"
best_path = root / "best_policy.pt"

saved_index = -1

while True:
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
    if rewards:
        latest_index = len(rewards) - 1
        latest = rewards[-1]
        previous_best = max(rewards[:-1], default=float("-inf"))
        if latest > previous_best and latest_index != saved_index and policy_path.exists():
            shutil.copyfile(policy_path, best_path)
            saved_index = latest_index
            print(f"best {latest}", flush=True)
    time.sleep(1)
