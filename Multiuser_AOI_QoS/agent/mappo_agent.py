# agent/mappo_agent.py

import os
import time
import numpy as np
import pandas as pd

import torch
import torch.optim as optim

from agent.actor_critic import PolicyNet, ValueNet
from agent.utils import collect_rollout, ppo_update
from config import (
    LR_ACTOR, LR_CRITIC, EPISODES,
    RESULTS_V2_DIR,
)

from utils.live_plot import LivePlotter


class MAPPOAgent:
    """
    MAPPO-style agent (centralised actor/critic, multi-user action).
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

    # --------------------------------------------------------------
    def train(self, env, episodes=EPISODES, tag="MAPPO"):
        """
        Train MAPPO on given environment.

        Returns logs dict:
          {"sum_rate": [...], "aoi": [...], "reward":[...], "fairness":[...]}
        """
        logs_dir = os.path.join(RESULTS_V2_DIR, "logs")
        figs_train_dir = os.path.join(RESULTS_V2_DIR, "figs", "training")
        os.makedirs(logs_dir, exist_ok=True)
        os.makedirs(figs_train_dir, exist_ok=True)

        # live plots (for this single run)
        plot_sr = LivePlotter(f"Sum-Rate ({tag})", "Sum-Rate")
        plot_aoi = LivePlotter(f"AoI ({tag})", "AoI")
        plot_r = LivePlotter(f"Reward ({tag})", "Reward")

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

            # update live plots
            plot_sr.update(ep, ep_sr)
            plot_aoi.update(ep, ep_aoi)
            plot_r.update(ep, ep_r)

            if (ep + 1) % 50 == 0 or ep == 0:
                print(
                    f"[MAPPO-{tag}] Ep {ep+1}/{episodes} | "
                    f"SumR={ep_sr:.3f}, AoI={ep_aoi:.3f}, Fair={ep_fair:.3f}, R={ep_r:.3f}",
                    flush=True,
                )

        # keep windows visible (just stop interactive mode)
        plot_sr.close()
        plot_aoi.close()
        plot_r.close()

        # ----- save per-run CSV -----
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
        print(f"🧾 MAPPO log saved to {csv_path}")

        # ----- save training curves for this tag -----
        import matplotlib.pyplot as plt

        # Sum-Rate curve
        plt.figure(figsize=(7, 3))
        plt.plot(df_run["Episode"], df_run["SumRate"], label="Sum-Rate")
        plt.xlabel("Episode")
        plt.ylabel("Sum-Rate")
        plt.title(f"Sum-Rate ({tag})")
        plt.grid(True)
        plt.legend()
        out_sr = os.path.join(figs_train_dir, f"training_sumrate_{tag}.png")
        plt.tight_layout()
        plt.savefig(out_sr, dpi=200)
        plt.close()

        # AoI curve
        plt.figure(figsize=(7, 3))
        plt.plot(df_run["Episode"], df_run["AoI"], label="AoI")
        plt.xlabel("Episode")
        plt.ylabel("AoI")
        plt.title(f"AoI ({tag})")
        plt.grid(True)
        plt.legend()
        out_aoi = os.path.join(figs_train_dir, f"training_aoi_{tag}.png")
        plt.tight_layout()
        plt.savefig(out_aoi, dpi=200)
        plt.close()

        # Reward curve
        plt.figure(figsize=(7, 4))
        plt.plot(df_run["Episode"], df_run["Reward"], label="Reward")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title(f"Reward ({tag})")
        plt.grid(True)
        plt.legend()
        out_r = os.path.join(figs_train_dir, f"training_reward_{tag}.png")
        plt.tight_layout()
        plt.savefig(out_r, dpi=200)
        plt.close()

        print(f"📈 Training curves for {tag} saved in {figs_train_dir}")

        return logs
