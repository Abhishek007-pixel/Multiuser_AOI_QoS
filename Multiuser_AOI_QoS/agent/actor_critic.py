# =====================================================================
# UPDATED: actor_critic.py
# HYBRID ACTION SPACE: Now outputs continuous NOMA power allocations 
# AND discrete RIS target selections.
# =====================================================================

import torch
import torch.nn as nn

class PolicyNet(nn.Module):
    """
    Outputs:
      - mu_p, std_p: parameters for scalar power fraction p in [0,1]
      - conc: concentration vector (size n_users) for Dirichlet over alphas
      - target_logits: discrete probabilities for selecting the RIS target user
    """
    def __init__(self, input_dim: int, n_users: int):
        super().__init__()
        hid = 128
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
        )
        # 1. Scalar P head (Continuous)
        self.mu_p = nn.Linear(hid, 1)
        self.logstd_p = nn.Parameter(torch.zeros(1))
        
        # 2. Dirichlet concentration head (Continuous)
        self.conc_head = nn.Sequential(
            nn.Linear(hid, n_users),
            nn.Softplus()  # strictly positive
        )
        
        # 3. RIS Target head (Discrete Categorical)
        self.target_head = nn.Linear(hid, n_users)

    def forward(self, x):
        z = self.trunk(x)
        mu_p = self.mu_p(z)
        std_p = torch.exp(self.logstd_p).expand_as(mu_p)
        conc = self.conc_head(z) + 1e-3 
        target_logits = self.target_head(z)
        
        return mu_p, std_p, conc, target_logits

class ValueNet(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        hid = 128
        self.net = nn.Sequential(
            nn.Linear(input_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, 1)
        )
    def forward(self, x):
        return self.net(x)