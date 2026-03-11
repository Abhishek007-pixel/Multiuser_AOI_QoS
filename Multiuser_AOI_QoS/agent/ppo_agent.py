# agent/ppo_agent.py

import os
import time
import numpy as np
import pandas as pd

import torch
import torch.optim as optim

from agent.actor_critic import PolicyNet, ValueNet
from agent.utils import collect_rollout, ppo_update
from config import LR_ACTOR, LR_CRITIC, EPISODES, RESULTS_V2_DIR


class PPOAgent:
    """
    Single-agent PPO baseline (no multi-agent coordination).
    """

def __init__(self, obs_dim, n_users):
    self.n_users = n_users

    # Safe device detection
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Networks
    self.policy = PolicyNet(obs_dim, n_users).to(self.device)
    self.value_fn = ValueNet(obs_dim).to(self.device)

    # Optimizers
    self.opt_p = optim.Adam(self.policy.parameters(), lr=LR_ACTOR)
    self.opt_v = optim.Adam(self.value_fn.parameters(), lr=LR_CRITIC)


    def train(self, env, episodes=EPISODES, tag="PPO"):
        logs_dir = os.path.join(RESULTS_V2_DIR, "logs")
        os.makedirs(logs_dir, exist_ok=True)

        logs = {"sum_rate": [], "aoi": [], "reward": [], "fairness": []}

        for ep in range(episodes):
            data = collect_rollout(env, self.policy, self.value_fn)
            ppo_update(self.policy, self.value_fn, self.opt_p, self.opt_v, data)

            ep_sr = float(np.mean(data["sumrate"]))
            ep_aoi = float(np.mean(data["aoi"]))
            ep_r = float(np.mean(data["rewards"]))
            ep_fair = float(np.mean(data["fairness"]))

            logs["sum_rate"].append(ep_sr)
            logs["aoi"].append(ep_aoi)
            logs["reward"].append(ep_r)
            logs["fairness"].append(ep_fair)

            if (ep + 1) % 50 == 0 or ep == 0:
                print(
                    f"[PPO-{tag}] Ep {ep+1}/{episodes} | "
                    f"SumR={ep_sr:.3f}, AoI={ep_aoi:.3f}, Fair={ep_fair:.3f}, R={ep_r:.3f}",
                    flush=True,
                )

        # save CSV
        ts = time.strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(logs_dir, f"training_log_{tag}.csv")
        df_run = pd.DataFrame({
            "Episode": list(range(len(logs["sum_rate"]))),
            "SumRate": logs["sum_rate"],
            "AoI": logs["aoi"],
            "Reward": logs["reward"],
            "Fairness": logs["fairness"],
        })
        df_run.to_csv(csv_path, index=False)
        print(f"🧾 PPO log saved to {csv_path}")

        return logs
