# main.py

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config
from config import (
    EPISODES, RESULTS_V2_DIR,
)

from environment.noma_env import RISNOMAEnv
from agent.mappo_agent import MAPPOAgent
from agent.ppo_agent import PPOAgent
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---------------------------------
# Prepare directories
# ---------------------------------
logs_dir = os.path.join(RESULTS_V2_DIR, "logs")
figs_train_dir = os.path.join(RESULTS_V2_DIR, "figs", "training")
figs_summary_dir = os.path.join(RESULTS_V2_DIR, "figs", "summary")
episodes_dir = os.path.join(RESULTS_V2_DIR, "episodes")

for d in [logs_dir, figs_train_dir, figs_summary_dir, episodes_dir]:
    os.makedirs(d, exist_ok=True)


Pmax_values = [5, 10, 15, 20, 25, 30]
user_values = [4, 6]


def run_experiment(Pmax_dbm, n_users, mode="MAPPO"):
    print(f"\n=== {mode} | N={n_users} | Pmax={Pmax_dbm} dBm ===")

    # set global config so env remains consistent with paper
    config.P_MAX_DBM = float(Pmax_dbm)
    config.N_USERS = n_users
    config.reassign_user_types()

    env = RISNOMAEnv(n_users=n_users)
    obs_dim = env.state().shape[0]

    tag = f"{mode}_P{Pmax_dbm}_N{n_users}"

    if mode == "MAPPO":
        agent = MAPPOAgent(obs_dim, n_users)
        logs = agent.train(env, episodes=EPISODES, tag=tag)
    else:
        agent = PPOAgent(obs_dim, n_users)
        logs = agent.train(env, episodes=EPISODES, tag=tag)

    tail = min(200, len(logs["sum_rate"]))
    avg_sum = float(np.mean(logs["sum_rate"][-tail:]))
    avg_aoi = float(np.mean(logs["aoi"][-tail:]))
    avg_fair = float(np.mean(logs["fairness"][-tail:]))
    avg_reward = float(np.mean(logs["reward"][-tail:]))

    print(
        f"→ [{tag}] Avg over last {tail} eps | "
        f"SumRate={avg_sum:.3f}, AoI={avg_aoi:.3f}, Fair={avg_fair:.3f}, R={avg_reward:.3f}"
    )

    return {
        "Mode": mode,
        "Users": n_users,
        "Pmax": Pmax_dbm,
        "SumRate": avg_sum,
        "AoI": avg_aoi,
        "Fairness": avg_fair,
        "Reward": avg_reward,
    }


# ---------------------------------
# Run all experiments
# ---------------------------------
all_results = []

for n in user_values:
    for P in Pmax_values:
        all_results.append(run_experiment(P, n, mode="MAPPO"))
        all_results.append(run_experiment(P, n, mode="PPO"))

df = pd.DataFrame(all_results)
ts = time.strftime("%Y%m%d_%H%M%S")
summary_csv = os.path.join(logs_dir, f"summary_MAPPO_PPO_{ts}.csv")
df.to_csv(summary_csv, index=False)
print(f"\n✅ Combined summary saved to {summary_csv}")


# ---------------------------------
# Summary plots (N=4 focus, as in your graphs)
# ---------------------------------
df_n4 = df[df["Users"] == 4]

# 1) MAPPO vs PPO – Sumrate / AoI / Fairness
for metric, fname, title, ylabel in [
    ("SumRate", "compare_sumrate.png", "Sum-Rate vs Pmax (MAPPO vs PPO)", "Avg Sum-Rate (bpcu)"),
    ("AoI", "compare_aoi.png", "AoI vs Pmax (MAPPO vs PPO)", "Avg AoI"),
    ("Fairness", "compare_fairness.png", "Fairness vs Pmax (MAPPO vs PPO)", "Jain's Fairness Index"),
]:
    plt.figure(figsize=(6, 4))
    for mode in ["MAPPO", "PPO"]:
        sub = df_n4[df_n4["Mode"] == mode].sort_values("Pmax")
        plt.plot(sub["Pmax"], sub[metric], marker="o", label=mode)
    plt.xlabel("Pmax (dBm)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_summary_dir, fname), dpi=300)
    plt.close()

# 2) MAPPO only – AoI / Sum-Rate / Fairness vs Pmax
df_mappo_n4 = df_n4[df_n4["Mode"] == "MAPPO"].sort_values("Pmax")

plt.figure(figsize=(6, 4))
plt.plot(df_mappo_n4["Pmax"], df_mappo_n4["AoI"], marker="s", linestyle="--", label="Avg AoI")
plt.xlabel("Pmax (dBm)")
plt.ylabel("Average AoI")
plt.title("Average AoI vs Pmax (MAPPO)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figs_summary_dir, "aoi_vs_Pmax_MAPPO.png"), dpi=300)
plt.savefig(os.path.join(figs_summary_dir, "aoi_vs_Pmax.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(df_mappo_n4["Pmax"], df_mappo_n4["SumRate"], marker="o", label="Sum-Rate")
plt.xlabel("Pmax (dBm)")
plt.ylabel("Average Sum-Rate (bpcu)")
plt.title("Sum-Rate vs Pmax (MAPPO)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figs_summary_dir, "sumrate_vs_Pmax_MAPPO.png"), dpi=300)
plt.savefig(os.path.join(figs_summary_dir, "sumrate_vs_Pmax.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(df_mappo_n4["Pmax"], df_mappo_n4["Fairness"], marker="d", label="Fairness")
plt.xlabel("Pmax (dBm)")
plt.ylabel("Jain's Fairness Index")
plt.title("Fairness vs Pmax (MAPPO)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(figs_summary_dir, "fairness_vs_Pmax_MAPPO.png"), dpi=300)
plt.close()

# 3) Trade-off curve: Sum-Rate vs AoI (MAPPO, N=4)
plt.figure(figsize=(6, 4))
plt.plot(df_mappo_n4["AoI"], df_mappo_n4["SumRate"], marker="D")
plt.xlabel("Average AoI")
plt.ylabel("Average Sum-Rate (bpcu)")
plt.title("Sum-Rate vs AoI Trade-off (MAPPO, N=4)")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(figs_summary_dir, "tradeoff_sumrate_aoi.png"), dpi=300)
plt.close()

# 4) Global training curves (pick MAPPO N=4, Pmax=15 dBm as representative)
train_ref_tag = "MAPPO_P15_N4"
train_csv = os.path.join(logs_dir, f"training_log_{train_ref_tag}.csv")
if os.path.exists(train_csv):
    df_train = pd.read_csv(train_csv)

    plt.figure(figsize=(7, 3))
    plt.plot(df_train["Episode"], df_train["SumRate"], label="Sum-Rate")
    plt.xlabel("Episode")
    plt.ylabel("Sum-Rate (bpcu)")
    plt.title("Training Progress — Sum-Rate")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_summary_dir, "training_sumrate_curve.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(7, 3))
    plt.plot(df_train["Episode"], df_train["AoI"], label="AoI")
    plt.xlabel("Episode")
    plt.ylabel("AoI")
    plt.title("Training Progress — AoI")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_summary_dir, "training_aoi_curve.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(df_train["Episode"], df_train["Reward"], label="Reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Training Progress — Reward")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_summary_dir, "training_reward_curve.png"), dpi=300)
    plt.close()

print(f"\n📊 Summary plots saved in {figs_summary_dir}")
