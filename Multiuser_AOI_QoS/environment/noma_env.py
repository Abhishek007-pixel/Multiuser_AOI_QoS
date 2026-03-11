# ==============================================================================
# UPDATED: noma_env.py
# AI CONTROLS RIS: The AI explicitly passes the target_user_idx to physically 
# align the RIS for the next time step.
# ==============================================================================

import numpy as np
import torch
from config import *
import math

try:
    from environment.ris_channel import generate_effective_channels
except ImportError:
    from ris_channel import generate_effective_channels

SYSTEM_GAIN_SCALAR = 1e4

try:
    import scipy.special as sc_special
except ImportError:
    sc_special = None

def qinv_scalar(eps: float) -> float:
    e = float(np.clip(eps, 1e-10, 1 - 1e-10))
    if sc_special is not None:
        return math.sqrt(2.0) * sc_special.erfcinv(2.0 * e)
    return math.sqrt(-2.0 * math.log(e * math.sqrt(math.pi)))

_QINV_CONST = qinv_scalar(EPS_BLER) / np.log(2.0)

def spc_rate(gamma):
    g = torch.as_tensor(gamma, dtype=torch.float32).clamp_min(1e-12)
    V = 1.0 - 1.0 / (1.0 + g) ** 2
    term = torch.sqrt(V / K) * _QINV_CONST
    return torch.clamp(torch.log2(1.0 + g) - term, min=0.0)

def to_watt(dbm):
    return 1e-3 * (10 ** (dbm / 10.0))

class RISNOMAEnv:
    def __init__(self, n_users=N_USERS, ris_gain=RIS_GAIN):
        self.n = int(n_users)
        self.ris_gain = ris_gain
        self.reset()

    def sample_channel(self, target_user_idx=0):
        h_raw = generate_effective_channels(self.n, L=40, phase_type="aligned", target_user_idx=target_user_idx)
        h_adjusted = h_raw * SYSTEM_GAIN_SCALAR
        return h_adjusted.astype(np.float32)

    def reset(self):
        self.AoI = np.ones(self.n, dtype=np.float32)
        self.H = self.sample_channel(target_user_idx=0)
        self.t = 0
        self.Tmax = ROLLOUT_STEPS
        return self.state()

    def state(self):
        H_db = 10.0 * np.log10(np.maximum(self.H, 1e-15))
        AoI_norm = self.AoI / 20.0
        return np.concatenate([H_db, AoI_norm])

    def step(self, action):
        a = torch.as_tensor(action, dtype=torch.float32)

        # 1. Decode Action (Power)
        p_frac = float(torch.clamp(a[0], 0.0, 1.0).item())
        P_total = p_frac * to_watt(P_MAX_DBM)

        # 2. Decode Action (Alpha Split)
        a_alpha = a[1:self.n+1]
        if a_alpha.shape[0] < self.n:
            pad = torch.zeros(self.n - a_alpha.shape[0], dtype=a_alpha.dtype)
            a_alpha = torch.cat([a_alpha, pad], dim=0)
        elif a_alpha.shape[0] > self.n:
            a_alpha = a_alpha[:self.n]

        alpha = torch.softmax(a_alpha, dim=0).cpu().numpy()
        alpha = np.maximum(alpha, 1e-8)
        alpha = alpha / alpha.sum()

        # 3. Decode Action (AI's RIS Target Choice)
        # The AI explicitly chooses the user to point the RIS at!
        chosen_target_idx = int(a[-1].item())
        chosen_target_idx = max(0, min(self.n - 1, chosen_target_idx)) 

        # NOMA SIC Logic
        order = np.argsort(self.H)
        Hs = self.H[order]
        αs = alpha[order]

        rates = np.zeros(self.n, dtype=np.float32)
        noise = max(NOISE_WATT, 1e-15)

        for k in range(self.n):
            signal = float(αs[k] * P_total * Hs[k])
            interf = float(np.sum(αs[k + 1:] * P_total * Hs[k])) if (k + 1 < self.n) else 0.0
            gamma_k = signal / (noise + interf)
            rates[order[k]] = float(spc_rate(gamma_k).item())

        sum_rate = float(rates.sum())
        avg_aoi = float(self.AoI[IOT_IDX].mean()) if len(IOT_IDX) > 0 else 0.0
        qos_penalty = float(np.sum(np.maximum(0.0, R_TH - rates)))

        reward = (LAMBDA_RATE * sum_rate - LAMBDA_AOI * avg_aoi - MU_PENALTY * qos_penalty)

        for i in range(self.n):
            if i in IOT_IDX:
                self.AoI[i] = 1.0 if rates[i] >= R_TH else self.AoI[i] + 1.0

        # AI CONTROLS THE ENVIRONMENT: Apply the AI's target choice to the channel
        self.H = self.sample_channel(target_user_idx=chosen_target_idx)
        
        self.t += 1
        done = (self.t >= self.Tmax)

        return self.state(), reward, done, {
            "rates": rates,
            "AoI": self.AoI.copy(),
            "penalty": qos_penalty,
            "p_frac": p_frac
        }