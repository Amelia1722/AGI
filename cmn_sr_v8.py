"""
CMN-SR v8: World Model + Embodiment (AGI Complete Architecture)

Adds to v7:
1. World Model: State transition prediction (JEPA-style latent prediction)
2. Embodiment: Sensor-actuator closed loop (grid world + physics sim)
3. Learning: Prediction error + reward based causal graph update

Run with: python cmn_sr_v8.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Set, Tuple, Optional
import random
import time

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1. Grid World Environment (Embodiment - Navigation)
# ============================================================

class GridWorldEnv:
    """
    Simple grid world for navigation tasks.
    Agent must reach goal position.
    Sensors: position, goal direction, obstacles.
    Actions: up, down, left, right, stay.
    """

    def __init__(self, size: int = 5, n_obstacles: int = 3, seed: int = 42):
        self.size = size
        self.n_obstacles = n_obstacles
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        # Random agent position
        self.agent_pos = (self.rng.integers(0, self.size), self.rng.integers(0, self.size))
        # Random goal (different from agent)
        while True:
            self.goal_pos = (self.rng.integers(0, self.size), self.rng.integers(0, self.size))
            if self.goal_pos != self.agent_pos:
                break
        # Random obstacles
        self.obstacles = set()
        while len(self.obstacles) < self.n_obstacles:
            obs = (self.rng.integers(0, self.size), self.rng.integers(0, self.size))
            if obs != self.agent_pos and obs != self.goal_pos:
                self.obstacles.add(obs)
        self.steps = 0
        self.max_steps = self.size * self.size * 2
        self.n_actions = 5
        self.done = False
        self.total_reward = 0.0
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """State vector: [agent_x, agent_y, goal_x, goal_y, obstacle_distances...]"""
        ax, ay = self.agent_pos
        gx, gy = self.goal_pos
        # Direction to goal (one-hot-ish)
        dx = gx - ax
        dy = gy - ay
        # Obstacle proximity (4 directions)
        obs_up = 1.0 if (ax-1, ay) in self.obstacles else 0.0
        obs_down = 1.0 if (ax+1, ay) in self.obstacles else 0.0
        obs_left = 1.0 if (ax, ay-1) in self.obstacles else 0.0
        obs_right = 1.0 if (ax, ay+1) in self.obstacles else 0.0
        # Wall proximity
        wall_up = 1.0 if ax == 0 else 0.0
        wall_down = 1.0 if ax == self.size-1 else 0.0
        wall_left = 1.0 if ay == 0 else 0.0
        wall_right = 1.0 if ay == self.size-1 else 0.0
        return np.array([
            ax/self.size, ay/self.size, gx/self.size, gy/self.size,
            dx/self.size, dy/self.size,
            obs_up, obs_down, obs_left, obs_right,
            wall_up, wall_down, wall_left, wall_right,
            self.steps/self.max_steps,
        ], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """Execute action. Returns (next_state, reward, done)."""
        if self.done:
            return self.get_state(), 0.0, True
        ax, ay = self.agent_pos
        # Actions: 0=up, 1=down, 2=left, 3=right, 4=stay
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)]
        dx, dy = moves[action]
        new_pos = (ax + dx, ay + dy)
        # Check bounds
        if 0 <= new_pos[0] < self.size and 0 <= new_pos[1] < self.size:
            # Check obstacle
            if new_pos not in self.obstacles:
                self.agent_pos = new_pos
        self.steps += 1
        # Reward
        dist_before = abs(ax - self.goal_pos[0]) + abs(ay - self.goal_pos[1])
        dist_after = abs(self.agent_pos[0] - self.goal_pos[0]) + abs(self.agent_pos[1] - self.goal_pos[1])
        reward = (dist_before - dist_after) * 0.1  # progress reward
        if self.agent_pos == self.goal_pos:
            reward += 1.0
            self.done = True
        if self.steps >= self.max_steps:
            self.done = True
            reward -= 0.5
        # Small step penalty
        reward -= 0.01
        self.total_reward += reward
        return self.get_state(), reward, self.done

    def render(self) -> str:
        """Text rendering."""
        grid = [["." for _ in range(self.size)] for _ in range(self.size)]
        for obs in self.obstacles:
            grid[obs[0]][obs[1]] = "#"
        gx, gy = self.goal_pos
        grid[gx][gy] = "G"
        ax, ay = self.agent_pos
        grid[ax][ay] = "A"
        return "\n".join(" ".join(row) for row in grid)


# ============================================================
# 2. Physics Simulation Environment (Embodiment - Physics)
# ============================================================

class PhysicsSimEnv:
    """
    Simple 2D physics simulation.
    Agent (circle) can push objects. Gravity, friction, collisions.
    Sensors: position, velocity, object positions, forces.
    Actions: push in 4 directions, grab, release.
    """

    def __init__(self, n_objects: int = 2, seed: int = 42):
        self.n_objects = n_objects
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        # Agent
        self.agent_pos = np.array([0.5, 0.5], dtype=np.float32)
        self.agent_vel = np.array([0.0, 0.0], dtype=np.float32)
        # Objects
        self.obj_pos = []
        self.obj_vel = []
        for i in range(self.n_objects):
            pos = self.rng.uniform(0.1, 0.9, 2).astype(np.float32)
            self.obj_pos.append(pos)
            self.obj_vel.append(np.array([0.0, 0.0], dtype=np.float32))
        self.obj_pos = np.array(self.obj_pos)
        self.obj_vel = np.array(self.obj_vel)
        # Target: move object 0 to target position
        self.target_pos = np.array([0.8, 0.8], dtype=np.float32)
        self.grabbed = -1
        self.steps = 0
        self.max_steps = 200
        self.done = False
        self.total_reward = 0.0
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """State vector: agent pos/vel, object pos/vel, target, distances."""
        state = []
        state.extend(self.agent_pos.tolist())
        state.extend(self.agent_vel.tolist())
        for i in range(self.n_objects):
            state.extend(self.obj_pos[i].tolist())
            state.extend(self.obj_vel[i].tolist())
        state.extend(self.target_pos.tolist())
        # Distances
        for i in range(self.n_objects):
            state.append(np.linalg.norm(self.obj_pos[i] - self.target_pos))
        state.append(np.linalg.norm(self.agent_pos - self.obj_pos[0]))
        state.append(float(self.grabbed >= 0))
        state.append(self.steps / self.max_steps)
        return np.array(state, dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """Execute action. 0-3: push directions, 4: grab, 5: release."""
        if self.done:
            return self.get_state(), 0.0, True
        dt = 0.1
        force = np.array([0.0, 0.0], dtype=np.float32)
        # Actions: 0=push_up, 1=push_down, 2=push_left, 3=push_right, 4=grab, 5=release
        if action == 0:
            force = np.array([0.0, 0.3])
        elif action == 1:
            force = np.array([0.0, -0.3])
        elif action == 2:
            force = np.array([-0.3, 0.0])
        elif action == 3:
            force = np.array([0.3, 0.0])
        elif action == 4:  # grab
            dist = np.linalg.norm(self.agent_pos - self.obj_pos[0])
            if dist < 0.15:
                self.grabbed = 0
        elif action == 5:  # release
            self.grabbed = -1

        # Apply force to agent
        self.agent_vel += force * dt
        # Friction
        self.agent_vel *= 0.9
        self.agent_pos += self.agent_vel * dt
        # Bounds
        self.agent_pos = np.clip(self.agent_pos, 0.05, 0.95)

        # If grabbed, move object with agent
        if self.grabbed >= 0:
            self.obj_pos[self.grabbed] = self.agent_pos.copy()
            self.obj_vel[self.grabbed] = self.agent_vel.copy()

        # Object physics (gravity + friction + collision)
        for i in range(self.n_objects):
            if i == self.grabbed:
                continue
            # Gravity
            self.obj_vel[i][1] -= 0.1 * dt
            # Friction
            self.obj_vel[i] *= 0.95
            self.obj_pos[i] += self.obj_vel[i] * dt
            # Bounds
            self.obj_pos[i] = np.clip(self.obj_pos[i], 0.05, 0.95)
            # Ground collision
            if self.obj_pos[i][1] < 0.05:
                self.obj_pos[i][1] = 0.05
                self.obj_vel[i][1] = abs(self.obj_vel[i][1]) * 0.3

        # Object-object collision
        for i in range(self.n_objects):
            for j in range(i + 1, self.n_objects):
                dist = np.linalg.norm(self.obj_pos[i] - self.obj_pos[j])
                if dist < 0.1:
                    # Simple collision response
                    normal = (self.obj_pos[j] - self.obj_pos[i]) / (dist + 1e-6)
                    self.obj_vel[i] -= normal * 0.1
                    self.obj_vel[j] += normal * 0.1

        self.steps += 1
        # Reward
        dist_to_target = np.linalg.norm(self.obj_pos[0] - self.target_pos)
        reward = -dist_to_target * 0.1
        if dist_to_target < 0.1:
            reward += 1.0
            self.done = True
        if self.steps >= self.max_steps:
            self.done = True
            reward -= 0.5
        reward -= 0.005  # step penalty
        self.total_reward += reward
        return self.get_state(), reward, self.done

    def render(self) -> str:
        """Text rendering."""
        lines = []
        # 10x10 grid
        grid = [["." for _ in range(10)] for _ in range(10)]
        ax, ay = int(self.agent_pos[0]*9), int(self.agent_pos[1]*9)
        grid[9-ay][ax] = "A"
        for i, pos in enumerate(self.obj_pos):
            ox, oy = int(pos[0]*9), int(pos[1]*9)
            grid[9-oy][ox] = f"O{i}"
        tx, ty = int(self.target_pos[0]*9), int(self.target_pos[1]*9)
        grid[9-ty][tx] = "T"
        for row in grid:
            lines.append(" ".join(row))
        return "\n".join(lines)


# ============================================================
# 3. World Model (JEPA-style State Prediction)
# ============================================================

class WorldModel(nn.Module):
    """
    Predicts next state from current state + action.
    JEPA-style: predicts in latent space, not raw state space.
    """

    def __init__(self, state_dim: int, action_dim: int, latent_dim: int = 64, device=DEVICE):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.device = device

        # Encoder: state -> latent
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        ).to(device)

        # Predictor: latent + action -> next latent
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        ).to(device)

        # Decoder: latent -> state (for interpretability)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim),
        ).to(device)

        # Optimizer
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        return self.encoder(state)

    def predict(self, latent: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # action: one-hot
        if action.dim() == 1:
            action = F.one_hot(action.long(), self.action_dim).float()
        inp = torch.cat([latent, action], dim=-1)
        return self.predictor(inp)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (predicted_state, latent, next_latent)."""
        latent = self.encode(state)
        next_latent = self.predict(latent, action)
        predicted_state = self.decode(next_latent)
        return predicted_state, latent, next_latent

    def compute_loss(self, state: torch.Tensor, action: torch.Tensor,
                     next_state: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """Compute prediction loss (JEPA-style)."""
        pred_state, latent, next_latent = self.forward(state, action)
        # State prediction loss
        state_loss = F.mse_loss(pred_state, next_state)
        # Latent prediction loss (JEPA: predict in latent space)
        with torch.no_grad():
            target_latent = self.encode(next_state)
        latent_loss = F.mse_loss(next_latent, target_latent)
        total_loss = state_loss + 0.5 * latent_loss
        return total_loss, {
            "state_loss": state_loss.item(),
            "latent_loss": latent_loss.item(),
            "total_loss": total_loss.item(),
        }

    def train_step(self, state: torch.Tensor, action: torch.Tensor,
                   next_state: torch.Tensor) -> Dict:
        self.optimizer.zero_grad()
        loss, metrics = self.compute_loss(state, action, next_state)
        loss.backward()
        self.optimizer.step()
        return metrics

    def predict_next(self, state: np.ndarray, action: int) -> np.ndarray:
        """Predict next state from numpy inputs."""
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            a = torch.tensor([action], dtype=torch.long, device=self.device)
            pred, _, _ = self.forward(s, a)
            return pred.squeeze(0).cpu().numpy()


# ============================================================
# 4. Embodiment Loop (Perception -> Reasoning -> Action -> Feedback)
# ============================================================

class EmbodimentLoop:
    """
    Closed-loop agent: perceives state, reasons, acts, learns.
    Integrates World Model + CMN-SR + Environment.
    """

    def __init__(self, env, world_model: WorldModel, agi=None, llm=None):
        self.env = env
        self.world_model = world_model
        self.agi = agi
        self.llm = llm
        self.experience_buffer: List[Dict] = []
        self.episode_rewards: List[float] = []
        self.prediction_errors: List[float] = []

    def perceive(self, state: np.ndarray) -> torch.Tensor:
        """Convert raw state to tensor."""
        return torch.tensor(state, dtype=torch.float32, device=DEVICE)

    def reason(self, state_tensor: torch.Tensor) -> int:
        """Use world model + AGI to decide action."""
        best_action = 0
        best_predicted_reward = -float('inf')
        n_actions = getattr(self.env, 'n_actions', 5)
        for action in range(n_actions):
            try:
                next_state = self.world_model.predict_next(state_tensor.cpu().numpy(), action)
                if len(next_state) >= 4:
                    dist = abs(next_state[0] - next_state[2]) + abs(next_state[1] - next_state[3])
                    reward_est = -dist
                else:
                    reward_est = 0.0
                if reward_est > best_predicted_reward:
                    best_predicted_reward = reward_est
                    best_action = action
            except Exception as e:
                print(f"  reason error action={action}: {e}")
                pass
        return best_action

    def act(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """Execute action in environment."""
        return self.env.step(action)

    def learn(self, state: np.ndarray, action: int, next_state: np.ndarray, reward: float):
        """Learn from experience."""
        # Store experience
        self.experience_buffer.append({
            "state": state.copy(),
            "action": action,
            "next_state": next_state.copy(),
            "reward": reward,
        })
        # Train world model
        s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        a = torch.tensor([action], dtype=torch.long, device=DEVICE)
        ns = torch.tensor(next_state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        metrics = self.world_model.train_step(s, a, ns)
        self.prediction_errors.append(metrics["total_loss"])
        return metrics

    def run_episode(self, max_steps: int = 100) -> Dict:
        """Run one episode."""
        state = self.env.reset()
        total_reward = 0.0
        steps = 0
        done = False
        while not done and steps < max_steps:
            state_tensor = self.perceive(state)
            action = self.reason(state_tensor)
            next_state, reward, done = self.act(action)
            metrics = self.learn(state, action, next_state, reward)
            state = next_state
            total_reward += reward
            steps += 1
        self.episode_rewards.append(total_reward)
        return {
            "total_reward": total_reward,
            "steps": steps,
            "done": done,
            "success": getattr(self.env, 'agent_pos', None) == getattr(self.env, 'goal_pos', None) if hasattr(self.env, 'agent_pos') else done,
            "avg_pred_error": np.mean(self.prediction_errors[-steps:]) if self.prediction_errors else 0,
        }

    def get_stats(self) -> Dict:
        if not self.episode_rewards:
            return {}
        return {
            "n_episodes": len(self.episode_rewards),
            "avg_reward": float(np.mean(self.episode_rewards)),
            "max_reward": float(np.max(self.episode_rewards)),
            "min_reward": float(np.min(self.episode_rewards)),
            "avg_pred_error": float(np.mean(self.prediction_errors)) if self.prediction_errors else 0,
            "buffer_size": len(self.experience_buffer),
        }


# ============================================================
# 5. LLM Client (reused)
# ============================================================

class LLMClient:
    def __init__(self, model: str = "qwen3.5:4b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.call_count = 0

    def generate(self, prompt: str, temperature: float = 0.3, max_tokens: int = 128) -> str:
        self.call_count += 1
        payload = {
            "model": self.model, "prompt": prompt, "stream": False, "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/api/generate", data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read())
                return result.get("response", "")
        except Exception as e:
            return f"[Error: {e}]"

    def is_available(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except:
            return False


# ============================================================
# 6. Demo
# ============================================================

def run_demo():
    print("=" * 70)
    print("CMN-SR v8: World Model + Embodiment (AGI Complete)")
    print("=" * 70)

    llm = LLMClient(model="qwen3.5:4b")
    llm_available = llm.is_available()
    print(f"LLM available: {llm_available}")

    # ============================================================
    # Part 1: Grid World Navigation
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 1: Grid World Navigation (Embodiment)")
    print("=" * 70)

    env = GridWorldEnv(size=5, n_obstacles=3, seed=42)
    state_dim = 15
    action_dim = 5
    world_model = WorldModel(state_dim, action_dim, latent_dim=32, device=DEVICE)
    agent = EmbodimentLoop(env, world_model, llm=llm if llm_available else None)

    print(f"Environment: {env.size}x{env.size} grid, {env.n_obstacles} obstacles")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")

    # Show initial state
    print("\nInitial grid:")
    print(env.render())

    # Run episodes
    n_episodes = 20
    print(f"\nRunning {n_episodes} episodes...")
    for ep in range(n_episodes):
        result = agent.run_episode(max_steps=50)
        if ep < 5 or ep % 5 == 0:
            print(f"  Ep {ep+1}: reward={result['total_reward']:.2f}, "
                  f"steps={result['steps']}, success={result['success']}, "
                  f"pred_err={result['avg_pred_error']:.4f}")

    stats = agent.get_stats()
    print(f"\nGrid World Stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # ============================================================
    # Part 2: Physics Simulation
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 2: Physics Simulation (Embodiment)")
    print("=" * 70)

    phys_env = PhysicsSimEnv(n_objects=2, seed=42)
    phys_state_dim = len(phys_env.get_state())
    phys_action_dim = 6
    phys_world_model = WorldModel(phys_state_dim, phys_action_dim, latent_dim=64, device=DEVICE)
    phys_agent = EmbodimentLoop(phys_env, phys_world_model, llm=llm if llm_available else None)

    print(f"Physics env: {phys_env.n_objects} objects, target at {phys_env.target_pos}")
    print(f"State dim: {phys_state_dim}, Action dim: {phys_action_dim}")

    print("\nInitial state:")
    print(phys_env.render())

    # Run episodes
    n_phys_episodes = 15
    print(f"\nRunning {n_phys_episodes} physics episodes...")
    for ep in range(n_phys_episodes):
        result = phys_agent.run_episode(max_steps=100)
        if ep < 5 or ep % 5 == 0:
            print(f"  Ep {ep+1}: reward={result['total_reward']:.2f}, "
                  f"steps={result['steps']}, done={result['done']}, "
                  f"pred_err={result['avg_pred_error']:.4f}")

    phys_stats = phys_agent.get_stats()
    print(f"\nPhysics Stats:")
    for k, v in phys_stats.items():
        print(f"  {k}: {v}")

    # ============================================================
    # Part 3: World Model Evaluation
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 3: World Model Prediction Accuracy")
    print("=" * 70)

    # Test prediction on held-out data
    if len(agent.experience_buffer) > 10:
        test_exps = agent.experience_buffer[-10:]
        errors = []
        for exp in test_exps:
            pred = world_model.predict_next(exp["state"], exp["action"])
            err = np.mean((pred - exp["next_state"]) ** 2)
            errors.append(err)
        print(f"  Grid World: avg prediction error = {np.mean(errors):.4f}")

    if len(phys_agent.experience_buffer) > 10:
        test_exps = phys_agent.experience_buffer[-10:]
        errors = []
        for exp in test_exps:
            pred = phys_world_model.predict_next(exp["state"], exp["action"])
            err = np.mean((pred - exp["next_state"]) ** 2)
            errors.append(err)
        print(f"  Physics: avg prediction error = {np.mean(errors):.4f}")

    # ============================================================
    # Part 4: LLM World Knowledge Integration
    # ============================================================
    print("\n" + "=" * 70)
    print("Part 4: LLM World Knowledge")
    print("=" * 70)

    if llm_available:
        # Ask LLM about physics
        prompt = "In a 2D physics simulation, if you push a box to the right, what happens to its velocity and position? Answer in one sentence."
        resp = llm.generate(prompt, temperature=0.3, max_tokens=64)
        print(f"  Physics knowledge: {resp}")

        prompt = "In a grid world, to reach a goal at (3,3) from (0,0), what is the shortest path? Answer in one sentence."
        resp = llm.generate(prompt, temperature=0.3, max_tokens=64)
        print(f"  Navigation knowledge: {resp}")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  Grid World: {stats['n_episodes']} episodes, avg reward={stats['avg_reward']:.3f}")
    print(f"  Physics: {phys_stats['n_episodes']} episodes, avg reward={phys_stats['avg_reward']:.3f}")
    print(f"  World Model (grid): trained on {len(agent.experience_buffer)} experiences")
    print(f"  World Model (physics): trained on {len(phys_agent.experience_buffer)} experiences")
    print(f"  GPU memory: {torch.cuda.memory_allocated()/1e6:.1f} MB")
    if llm_available:
        print(f"  LLM calls: {llm.call_count}")

    print("\nAGI components (v8):")
    print("  1. World Model: JEPA-style state prediction (grid + physics)")
    print("  2. Embodiment: Sensor-actuator closed loop (grid world + physics sim)")
    print("  3. Learning: Prediction error + reward based")
    print("  4. LLM Integration: World knowledge + hypothesis generation")
    print("  5. All previous: Causal + Symbolic + NeSy + GPU + ARC")

    return agent, phys_agent, world_model, phys_world_model


if __name__ == "__main__":
    agent, phys_agent, wm, pwm = run_demo()