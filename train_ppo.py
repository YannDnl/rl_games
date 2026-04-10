"""
PPO training for the Tetris agent.

Usage:
    python train_ppo.py
    python train_ppo.py --steps 2000000 --n_envs 8 --checkpoint checkpoints/ppo.pt
"""

import argparse
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium

from agent.env import TetrisEnv
from agent.mind import ActorCritic, ActorCriticCNN, OBS_DIM, N_ACTIONS

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
N_STEPS       = 512     # frames collected per env per rollout
N_EPOCHS      = 4       # gradient epochs per rollout
BATCH_SIZE    = 256
LR            = 3e-4
GAMMA         = 0.99
GAE_LAMBDA    = 0.95
CLIP_EPS      = 0.2
ENTROPY_COEF  = 0.05
VALUE_COEF    = 0.5
MAX_GRAD_NORM = 0.5
LOG_EVERY     = 50_000   # steps between console logs
SAVE_EVERY    = 200_000  # steps between checkpoints


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class PPOBuffer:
    def __init__(self, n_steps: int, n_envs: int, obs_dim: int):
        shape = (n_steps, n_envs)
        self.obs       = np.zeros((*shape, obs_dim), dtype=np.float32)
        self.actions   = np.zeros(shape, dtype=np.int64)
        self.rewards   = np.zeros(shape, dtype=np.float32)
        self.dones     = np.zeros(shape, dtype=np.float32)
        self.log_probs = np.zeros(shape, dtype=np.float32)
        self.values    = np.zeros(shape, dtype=np.float32)
        self.ptr = 0

    def store(self, obs, actions, rewards, dones, log_probs, values):
        i = self.ptr
        self.obs[i]       = obs
        self.actions[i]   = actions
        self.rewards[i]   = rewards
        self.dones[i]     = dones
        self.log_probs[i] = log_probs
        self.values[i]    = values
        self.ptr += 1

    def compute_gae(self, last_values: np.ndarray, last_dones: np.ndarray):
        """GAE computed independently per env, then left in (n_steps, n_envs) shape."""
        n = self.ptr
        adv = np.zeros((n, last_values.shape[0]), dtype=np.float32)
        gae = np.zeros_like(last_values)
        for t in reversed(range(n)):
            nv = last_values      if t == n - 1 else self.values[t + 1]
            nd = last_dones       if t == n - 1 else self.dones[t + 1]
            delta = self.rewards[t] + GAMMA * nv * (1 - nd) - self.values[t]
            gae   = delta + GAMMA * GAE_LAMBDA * (1 - nd) * gae
            adv[t] = gae
        returns = adv + self.values[:n]
        return returns, adv

    def tensors(self, returns, advantages, device):
        """Flatten (n_steps, n_envs, ...) → (n_steps * n_envs, ...) and move to device."""
        n_total = self.ptr * self.obs.shape[1]
        to = lambda a, dt: torch.tensor(a, dtype=dt).to(device)
        return (
            to(self.obs[:self.ptr].reshape(n_total, -1), torch.float32),
            to(self.actions[:self.ptr].reshape(n_total),  torch.long),
            to(self.log_probs[:self.ptr].reshape(n_total), torch.float32),
            to(returns.reshape(n_total),                   torch.float32),
            to(advantages.reshape(n_total),                torch.float32),
        )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(total_steps: int, checkpoint_path: str, resume: bool, arch: str, n_envs: int):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  |  arch={arch}  n_envs={n_envs}  obs_dim={OBS_DIM}")

    model = (ActorCriticCNN() if arch == "cnn" else ActorCritic(OBS_DIM, N_ACTIONS)).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = optim.Adam(model.parameters(), lr=LR)
    buffer    = PPOBuffer(N_STEPS, n_envs, OBS_DIM)

    envs = gymnasium.vector.SyncVectorEnv([lambda: TetrisEnv() for _ in range(n_envs)])

    steps_done = 0
    if resume and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        steps_done = ckpt.get("step", 0)
        print(f"Resumed from step {steps_done}")

    obs, _    = envs.reset()                      # (n_envs, obs_dim)
    dones     = np.zeros(n_envs, dtype=np.float32)
    ep_rets   = np.zeros(n_envs, dtype=np.float32)
    ep_history = deque(maxlen=100)
    next_log  = steps_done + LOG_EVERY
    next_save = steps_done + SAVE_EVERY

    print(f"\n{'Steps':>10} | {'Episodes':>9} | {'Mean Ret':>10} | {'Max Ret':>10}")
    print("-" * 48)

    while steps_done < total_steps:

        # ── collect rollout ──────────────────────────────────────────────
        buffer.ptr = 0
        for _ in range(N_STEPS):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                actions, log_probs, values = model.act(obs_t)
            a  = actions.cpu().numpy()
            lp = log_probs.cpu().numpy()
            v  = values.cpu().numpy()

            next_obs, rewards, terminated, truncated, _ = envs.step(a)
            dones    = (terminated | truncated).astype(np.float32)
            ep_rets += rewards

            buffer.store(obs, a, rewards, dones, lp, v)
            obs = next_obs
            steps_done += n_envs

            for i, d in enumerate(dones):
                if d:
                    ep_history.append(ep_rets[i])
                    ep_rets[i] = 0.0

        # bootstrap final values
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            _, last_vals = model(obs_t)
        returns, advantages = buffer.compute_gae(last_vals.cpu().numpy(), dones)
        obs_b, act_b, old_lp_b, ret_b, adv_b = buffer.tensors(returns, advantages, device)
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

        # ── PPO update ───────────────────────────────────────────────────
        n_total = N_STEPS * n_envs
        idx = np.arange(n_total)
        for _ in range(N_EPOCHS):
            np.random.shuffle(idx)
            for start in range(0, n_total, BATCH_SIZE):
                b = idx[start: start + BATCH_SIZE]
                log_probs_b, values_b, entropy = model.evaluate(obs_b[b], act_b[b])

                ratio = torch.exp(log_probs_b - old_lp_b[b])
                adv   = adv_b[b]
                policy_loss = -torch.min(
                    ratio * adv,
                    torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv,
                ).mean()
                value_loss = F.mse_loss(values_b, ret_b[b])
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # ── logging ──────────────────────────────────────────────────────
        if steps_done >= next_log and ep_history:
            print(f"{steps_done:>10} | {len(ep_history):>9} | "
                  f"{np.mean(ep_history):>10.2f} | {np.max(ep_history):>10.2f}")
            next_log = steps_done + LOG_EVERY

        # ── checkpoint ───────────────────────────────────────────────────
        if steps_done >= next_save:
            torch.save({"model": model.state_dict(), "step": steps_done, "arch": arch},
                       checkpoint_path)
            print(f"  -> checkpoint saved ({steps_done} steps)")
            next_save = steps_done + SAVE_EVERY

    torch.save({"model": model.state_dict(), "step": steps_done, "arch": arch}, checkpoint_path)
    print(f"\nDone. Final model saved to {checkpoint_path}")
    envs.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",      type=int,  default=1_000_000)
    parser.add_argument("--n_envs",     type=int,  default=8)
    parser.add_argument("--checkpoint", type=str,  default="checkpoints/ppo.pt")
    parser.add_argument("--resume",     action="store_true")
    parser.add_argument("--arch",       type=str,  default="cnn", choices=["cnn", "mlp"])
    args = parser.parse_args()
    train(args.steps, args.checkpoint, args.resume, args.arch, args.n_envs)
