# config.py – global parameters for RIS-NOMA MAPPO project

import os
import numpy as np

# -------------------------------
# Fast / full experiment control
# -------------------------------
FAST_MODE = False   # True → quick debug, False → full runs

# These will be overwritten by FAST_MODE block below
EPISODES = 2000
ROLLOUT_STEPS = 128

if FAST_MODE:
    EPISODES = 200          # quick tests
    ROLLOUT_STEPS = 32
else:
    EPISODES = 2000         # for prof / paper
    ROLLOUT_STEPS = 128

# -------------------------------
# Result directories
# -------------------------------
RESULTS_DIR = "results"          # old results (kept)
RESULTS_V2_DIR = "results_v2"    # new experiments

# We will create subfolders:
#   results_v2/logs
#   results_v2/figs/training
#   results_v2/figs/summary
#   results_v2/episodes
os.makedirs(RESULTS_V2_DIR, exist_ok=True)

# -------------------------------
# System / channel parameters
# (keep same spirit as original paper)
# -------------------------------
SEED = 42
np.random.seed(SEED)

N_USERS = 4              # default, can be overwritten in main
IOT_IDX = [0, 1]         # IoT users
EMBB_IDX = [2, 3]        # eMBB users

# Short-packet communications
K = 100                  # blocklength
EPS_BLER = 1e-3          # target BLER

# RIS / power / noise
RIS_GAIN = 1.8
R_TH = 0.8               # QoS rate threshold (bps/Hz)
P_MAX_DBM = 10.0         # will be overwritten in main for each Pmax
NOISE_WATT = 1e-9

# -------------------------------
# Reward weights (tuned)
# -------------------------------
LAMBDA_RATE = 1.0   # λ1 – weight for sum-rate
LAMBDA_AOI  = 0.2   # λ2 – penalty on AoI
MU_PENALTY  = 0.05  # μ  – penalty for QoS / constraint violation

# -------------------------------
# MAPPO / PPO hyper-parameters
# -------------------------------
GAMMA        = 0.99
GAE_LAMBDA   = 0.95
LR_ACTOR     = 3e-4   # ηπ
LR_CRITIC    = 5e-4   # ηV
CLIP_EPS     = 0.2
ENTROPY_BONUS = 1e-3
GRAD_CLIP    = 0.5

PPO_EPOCHS   = 4
PPO_MINIBATCH = 64

# -------------------------------
# Helper: reassign user types
# (for different N – keeps env same as old paper)
# -------------------------------
def reassign_user_types():
    global IOT_IDX, EMBB_IDX
    if N_USERS == 4:
        IOT_IDX = [0, 1]
        EMBB_IDX = [2, 3]
    elif N_USERS == 6:
        IOT_IDX = [0, 1, 2]
        EMBB_IDX = [3, 4, 5]
    else:
        # default: treat all as IoT
        IOT_IDX = list(range(N_USERS))
        EMBB_IDX = []
