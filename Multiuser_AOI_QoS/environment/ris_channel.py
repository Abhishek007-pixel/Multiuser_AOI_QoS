# ==============================================================================
# UPDATED: ris_channel.py
# WHAT WE CHANGED: We upgraded the RIS from a random "disco ball" to a targeted 
# "smart spotlight". We added `target_user_idx` to `generate_effective_channels`.
# WHY WE DID THIS: Random phases destroy NOMA's sorting order and ruin the 
# massive N^2 signal gain required for Short Packet Communications. Each RIS 
# element can reflect incident signals while introducing a controllable phase 
# shift. By aligning the RIS phase matrix strictly to the target 
# user's channel, we mathematically cancel out the phase shifts and maximize 
# their received signal power.
# ==============================================================================

import numpy as np

# --------------------------------------------------------
# PHYSICS CONFIGURATION
# --------------------------------------------------------
# Reference Path Loss at 1 meter (-30 dB)
G0_DB = -30
G0 = 10 ** (G0_DB / 10.0)

# Path Loss Exponents (Alpha)
ALPHA_BR = 2.2  # BS -> RIS (LoS, usually good)
ALPHA_RU = 2.8  # RIS -> User (LoS/NLoS mix)
ALPHA_BU = 3.8  # BS -> User (Direct, usually blocked/weak)

# Locations (in meters, 2D coordinates)
LOC_BS = np.array([0, 0])
LOC_RIS = np.array([50, 10])  # RIS is 50m away

def get_dist(pos1, pos2):
    return np.linalg.norm(pos1 - pos2)

def path_loss(distance, alpha):
    """Computes Large-Scale Fading (Path Loss)."""
    d = max(distance, 1.0)
    return G0 * (d ** (-alpha))

def generate_user_locations(n_users, center=(50, 0), radius=10):
    """Randomly scatter users around a center point near the RIS."""
    locs = []
    for _ in range(n_users):
        r = radius * np.sqrt(np.random.rand())
        theta = 2 * np.pi * np.random.rand()
        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)
        locs.append(np.array([x, y]))
    return locs

# --------------------------------------------------------
# CHANNEL GENERATION
# --------------------------------------------------------
def generate_channels(n_users=4, L=40, seed=None):
    """Generate channels with Path Loss + Rayleigh Fading."""
    if seed is not None:
        np.random.seed(seed)

    # 1. Distances & Large-Scale Fading (Path Loss)
    d_BR = get_dist(LOC_BS, LOC_RIS)
    pl_BR = path_loss(d_BR, ALPHA_BR)
    user_locs = generate_user_locations(n_users)

    pl_RU_list = []
    pl_BU_list = []
    for u_loc in user_locs:
        d_RU = get_dist(LOC_RIS, u_loc)
        pl_RU_list.append(path_loss(d_RU, ALPHA_RU))
        d_BU = get_dist(LOC_BS, u_loc)
        pl_BU_list.append(path_loss(d_BU, ALPHA_BU))

    # 2. Small-Scale Fading (Rayleigh ~ CN(0,1))
    h_BR_small = (np.random.randn(L) + 1j * np.random.randn(L)) / np.sqrt(2)
    h_BR = np.sqrt(pl_BR) * h_BR_small

    g_list = []
    hB_list = []
    for i in range(n_users):
        g_small = (np.random.randn(L) + 1j * np.random.randn(L)) / np.sqrt(2)
        g_val = np.sqrt(pl_RU_list[i]) * g_small
        g_list.append(g_val)

        hB_small = (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
        hB_val = np.sqrt(pl_BU_list[i]) * hB_small
        hB_list.append(hB_val)

    return h_BR, g_list, hB_list

def ris_phase_matrix(L, phase_type="random", h_BR=None, g_u=None):
    """Build RIS reflection matrix Theta."""
    if phase_type == "random":
        phases = np.exp(1j * 2 * np.pi * np.random.rand(L))
    elif phase_type == "aligned":
        if h_BR is None or g_u is None:
            phases = np.ones(L, dtype=complex)
        else:
            # Passive Beamforming: Cancel out the random phase shifts
            phi_g = np.angle(g_u)
            phi_h = np.angle(h_BR)
            phases = np.exp(1j * (phi_g - phi_h))
    else:
        phases = np.ones(L, dtype=complex)
    return np.diag(phases)

def effective_channel(h_BR, g_u, h_Bu, Theta):
    """Compute |h_eff|^2 for a specific user."""
    cascaded = np.dot(g_u.conj(), np.dot(Theta, h_BR))
    return np.abs(h_Bu + cascaded)

def generate_effective_channels(n_users=4, L=40, phase_type="aligned", target_user_idx=0, seed=None):
    """Full pipeline: Geometry -> Path Loss -> Fading -> RIS -> Effective Gain"""
    h_BR, g_list, hB_list = generate_channels(n_users, L, seed)

    # We now point the RIS directly at the target user defined by the environment
    if phase_type == "aligned":
        Theta = ris_phase_matrix(L, "aligned", h_BR, g_list[target_user_idx])
    else:
        Theta = ris_phase_matrix(L, "random")

    h_eff = np.zeros(n_users, dtype=float)
    for i in range(n_users):
        val = effective_channel(h_BR, g_list[i], hB_list[i], Theta)
        h_eff[i] = val ** 2

    return h_eff