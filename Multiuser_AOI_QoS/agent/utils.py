# =====================================================================
# UPDATED: utils.py
# HYBRID PPO ROLLOUTS: Handles continuous NOMA actions and discrete RIS actions
# =====================================================================

import numpy as np
import torch

from config import (
    ROLLOUT_STEPS, GAMMA, GAE_LAMBDA, CLIP_EPS,
    ENTROPY_BONUS, GRAD_CLIP, PPO_EPOCHS, PPO_MINIBATCH,
)

def collect_rollout(env, policy, value_fn):
    device = next(policy.parameters()).device

    states, actions, logp_list, values, rewards = [], [], [], [], []
    aoi_list, sumrate_list, fairness_list, dones = [], [], [], []

    s = env.reset()
    n_users = env.n

    for t in range(ROLLOUT_STEPS):
        s_t = torch.tensor(s[None, :], dtype=torch.float32, device=device)

        # Forward Pass
        mu_p, std_p, conc, target_logits = policy(s_t)

        # 1. Power fraction (Continuous)
        base_p = torch.distributions.Normal(mu_p, std_p)
        dist_p = torch.distributions.TransformedDistribution(
            base_p, [torch.distributions.transforms.SigmoidTransform()]
        )
        p_frac = dist_p.rsample()

        # 2. Power Split (Continuous)
        dirichlet = torch.distributions.Dirichlet(conc)
        alpha = dirichlet.rsample()

        # 3. RIS Target (Discrete)
        categorical = torch.distributions.Categorical(logits=target_logits)
        target_idx = categorical.sample()

        # Final Hybrid Action: [P_frac, alpha_1..alpha_n, target_idx]
        target_idx_float = target_idx.unsqueeze(-1).float()
        action = torch.cat([p_frac, alpha, target_idx_float], dim=-1)[0]

        # Total Log Probability
        logp_p = dist_p.log_prob(p_frac).sum(dim=-1)
        logp_a = dirichlet.log_prob(alpha)
        logp_target = categorical.log_prob(target_idx)
        logp_total = (logp_p + logp_a + logp_target)[0]

        v = value_fn(s_t)[0, 0]
        s_next, r, done, info = env.step(action.detach().cpu().numpy())

        rates = info["rates"]
        aoi_vec = info["AoI"]
        sum_r = float(rates.sum())
        avg_aoi = float(aoi_vec.mean())
        fairness = (np.sum(rates) ** 2) / (n_users * np.sum(rates ** 2) + 1e-9)

        states.append(s)
        actions.append(action.detach().cpu().numpy())
        logp_list.append(float(logp_total.detach()))
        values.append(float(v.detach()))
        rewards.append(float(r))
        aoi_list.append(avg_aoi)
        sumrate_list.append(sum_r)
        fairness_list.append(float(fairness))
        dones.append(float(done))

        s = env.reset() if done else s_next

    states_t   = torch.tensor(np.array(states), dtype=torch.float32, device=device)
    actions_t  = torch.tensor(np.array(actions), dtype=torch.float32, device=device)
    logp_old_t = torch.tensor(np.array(logp_list), dtype=torch.float32, device=device)

    values_np  = np.array(values, dtype=np.float32)
    rewards_np = np.array(rewards, dtype=np.float32)
    dones_np   = np.array(dones, dtype=np.float32)

    T = len(rewards_np)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0

    for t in reversed(range(T)):
        next_v = values_np[t + 1] if (t + 1) < T else 0.0
        nonterminal = 1.0 - dones_np[t]
        delta = rewards_np[t] + GAMMA * next_v * nonterminal - values_np[t]
        last_gae = delta + GAMMA * GAE_LAMBDA * nonterminal * last_gae
        adv[t] = last_gae

    returns_np = adv + values_np
    advantages_t = torch.tensor(adv, dtype=torch.float32, device=device)
    returns_t    = torch.tensor(returns_np, dtype=torch.float32, device=device)
    values_t     = torch.tensor(values_np, dtype=torch.float32, device=device)

    return {
        "states": states_t, "actions": actions_t, "logprobs": logp_old_t,
        "values": values_t, "returns": returns_t, "advantages": advantages_t,
        "rewards": rewards_np, "aoi": np.array(aoi_list, dtype=np.float32),
        "sumrate": np.array(sumrate_list, dtype=np.float32),
        "fairness": np.array(fairness_list, dtype=np.float32),
    }

def ppo_update(policy, value_fn, opt_p, opt_v, data):
    device = next(policy.parameters()).device

    states     = data["states"]
    actions    = data["actions"]
    old_logp   = data["logprobs"]
    returns    = data["returns"]
    advantages = data["advantages"]

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    N = states.size(0)

    for _ in range(PPO_EPOCHS):
        idx = torch.randperm(N, device=device)

        for start in range(0, N, PPO_MINIBATCH):
            end = start + PPO_MINIBATCH
            mb_idx = idx[start:end]

            s_b = states[mb_idx]
            a_b = actions[mb_idx]
            old_logp_b = old_logp[mb_idx]
            ret_b = returns[mb_idx]
            adv_b = advantages[mb_idx]

            mu_p, std_p, conc, target_logits = policy(s_b)

            base_p = torch.distributions.Normal(mu_p, std_p)
            dist_p = torch.distributions.TransformedDistribution(
                base_p, [torch.distributions.transforms.SigmoidTransform()]
            )
            dirichlet = torch.distributions.Dirichlet(conc)
            categorical = torch.distributions.Categorical(logits=target_logits)

            # Split hybrid actions
            p_b      = a_b[:, :1]
            alpha_b  = a_b[:, 1:-1]
            target_b = a_b[:, -1]

            logp_p = dist_p.log_prob(p_b).sum(dim=-1)
            logp_a = dirichlet.log_prob(alpha_b)
            logp_target = categorical.log_prob(target_b)
            logp_new = logp_p + logp_a + logp_target

            # Hybrid Entropy Bonus
            entropy_p = base_p.entropy().sum(dim=-1)
            entropy   = entropy_p + dirichlet.entropy() + categorical.entropy()

            ratio = torch.exp(logp_new - old_logp_b)
            surr1 = ratio * adv_b
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_b
            policy_loss = -torch.min(surr1, surr2).mean() - ENTROPY_BONUS * entropy.mean()

            v_pred = value_fn(s_b).squeeze(-1)
            value_loss = 0.5 * (ret_b - v_pred).pow(2).mean()

            opt_p.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), GRAD_CLIP)
            opt_p.step()

            opt_v.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(value_fn.parameters(), GRAD_CLIP)
            opt_v.step()