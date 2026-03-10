"""
Reinforcement Learning Recommendation System
Deep Q-Network that learns to suggest productivity-improving actions.
"""
import random
from collections import deque

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import joblib

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config


class DQNetwork(nn.Module):
    """Deep Q-Network architecture."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )

    def forward(self, x):
        return self.network(x)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class ProductivityEnvironment:
    """
    Simulated environment for RL training.
    State represents current user context,
    actions are productivity recommendations.
    """

    def __init__(self, data: pd.DataFrame):
        self.data = data.reset_index(drop=True)
        self.current_idx = 0
        self.state_cols = [
            "productivity_score", "hour", "distraction_rate",
            "app_category_encoded", "typing_speed_wpm",
            "addiction_score", "burnout_index", "focus_duration",
        ]

    def reset(self):
        """Reset to a random starting point."""
        self.current_idx = random.randint(0, len(self.data) - 10)
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """Get current state vector."""
        row = self.data.iloc[self.current_idx]
        state = []
        for col in self.state_cols:
            val = row.get(col, 0)
            state.append(float(val) if not pd.isna(val) else 0.0)
        return np.array(state, dtype=np.float32)

    def step(self, action: int):
        """
        Take action and return next state, reward, done.
        Actions: 0=take_break, 1=switch_task, 2=block_distractors,
                 3=start_deep_work, 4=continue_current
        """
        current_row = self.data.iloc[self.current_idx]
        current_prod = current_row.get("productivity_score", 0.5)
        current_distraction = current_row.get("distraction_rate", 0.3)
        current_addiction = current_row.get("addiction_score", 0.2)

        # Simulate action effects on productivity
        reward = 0.0

        if action == 0:  # take_break
            # Good when burnout is high
            if current_row.get("burnout_index", 0) > 0.4:
                reward = 0.5
            else:
                reward = -0.1  # Unnecessary break

        elif action == 1:  # switch_task
            # Good when focus duration is very long or distraction is high
            if current_distraction > 0.5 or current_row.get("focus_duration", 0) > 60:
                reward = 0.4
            else:
                reward = -0.05

        elif action == 2:  # block_distractors
            # Good when addiction/distraction is high
            if current_addiction > 0.3 or current_distraction > 0.4:
                reward = 0.6
            else:
                reward = 0.0

        elif action == 3:  # start_deep_work
            # Good when productivity is moderate and distraction is low
            if current_prod > 0.4 and current_distraction < 0.3:
                reward = 0.7
            elif current_prod < 0.3:
                reward = -0.2  # Too tired for deep work
            else:
                reward = 0.1

        elif action == 4:  # continue_current
            # Good when already productive
            if current_prod > 0.6:
                reward = 0.3
            else:
                reward = -0.1

        # Move to next session
        self.current_idx += 1
        done = self.current_idx >= len(self.data) - 1

        if done:
            next_state = self._get_state()
        else:
            next_state = self._get_state()

        return next_state, reward, done


class RLRecommender:
    """Deep Q-Learning recommendation system for productivity."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.params = config.RL_PARAMS
        self.policy_net = DQNetwork(
            self.params["state_dim"],
            self.params["action_dim"],
            self.params["hidden_dim"],
        ).to(self.device)
        self.target_net = DQNetwork(
            self.params["state_dim"],
            self.params["action_dim"],
            self.params["hidden_dim"],
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(
            self.policy_net.parameters(), lr=self.params["learning_rate"]
        )
        self.memory = ReplayBuffer(self.params["memory_size"])
        self.epsilon = self.params["epsilon_start"]
        self.metrics = {}

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, self.params["action_dim"] - 1)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)
            return int(q_values.argmax(dim=1).item())

    def _optimize(self):
        """Perform one step of DQN optimization."""
        if len(self.memory) < self.params["batch_size"]:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(
            self.params["batch_size"]
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        q_values = self.policy_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states_t).max(1)[0]
            target_q_values = rewards_t + self.params["gamma"] * next_q_values * (1 - dones_t)

        # Loss
        loss = nn.MSELoss()(q_values, target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def train(self, df: pd.DataFrame) -> dict:
        """Train the RL agent on simulated environment."""
        print("\n[RLRecommender] Training Deep Q-Network...")

        env = ProductivityEnvironment(df)
        episode_rewards = []

        for episode in range(self.params["num_episodes"]):
            state = env.reset()
            total_reward = 0
            steps = 0

            while True:
                action = self.select_action(state)
                next_state, reward, done = env.step(action)

                self.memory.push(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                steps += 1

                self._optimize()

                if done or steps >= 50:
                    break

            episode_rewards.append(total_reward)

            # Decay epsilon
            self.epsilon = max(
                self.params["epsilon_end"],
                self.epsilon * self.params["epsilon_decay"],
            )

            # Update target network periodically
            if episode % 10 == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(
                    f"  Episode {episode + 1}/{self.params['num_episodes']} — "
                    f"Avg Reward: {avg_reward:.3f} — Epsilon: {self.epsilon:.3f}"
                )

        self.metrics = {
            "avg_reward_last_100": round(float(np.mean(episode_rewards[-100:])), 4),
            "max_reward": round(float(max(episode_rewards)), 4),
            "final_epsilon": round(float(self.epsilon), 4),
        }

        print(f"[RLRecommender] Training complete.")
        print(f"  Avg reward (last 100): {self.metrics['avg_reward_last_100']}")

        return self.metrics

    def recommend(self, features: dict) -> dict:
        """Get a recommendation for the current state."""
        state_cols = [
            "productivity_score", "hour", "distraction_rate",
            "app_category_encoded", "typing_speed_wpm",
            "addiction_score", "burnout_index", "focus_duration",
        ]
        state = np.array(
            [float(features.get(col, 0)) for col in state_cols],
            dtype=np.float32,
        )

        self.policy_net.eval()
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t).cpu().numpy()[0]

        action_idx = int(np.argmax(q_values))

        # Softmax for confidence
        exp_q = np.exp(q_values - np.max(q_values))
        probs = exp_q / exp_q.sum()

        action_descriptions = {
            0: "Take a 10-minute break to recharge",
            1: "Switch to a different task for variety",
            2: "Block distracting apps for the next hour",
            3: "Start a 45-minute deep work session",
            4: "Continue with your current activity",
        }

        return {
            "recommended_action": config.RL_ACTIONS[action_idx],
            "description": action_descriptions[action_idx],
            "confidence": round(float(probs[action_idx]), 4),
            "all_actions": {
                config.RL_ACTIONS[i]: {
                    "q_value": round(float(q_values[i]), 4),
                    "probability": round(float(probs[i]), 4),
                }
                for i in range(len(config.RL_ACTIONS))
            },
        }

    def save(self):
        """Save the trained policy network."""
        torch.save(self.policy_net.state_dict(), config.MODELS_DIR / "rl_dqn.pt")
        joblib.dump(self.params, config.MODELS_DIR / "rl_params.pkl")
        print("[RLRecommender] Model saved.")

    def load(self):
        """Load the trained policy network."""
        self.params = joblib.load(config.MODELS_DIR / "rl_params.pkl")
        self.policy_net = DQNetwork(
            self.params["state_dim"],
            self.params["action_dim"],
            self.params["hidden_dim"],
        ).to(self.device)
        self.policy_net.load_state_dict(
            torch.load(config.MODELS_DIR / "rl_dqn.pt", map_location=self.device, weights_only=True)
        )
        self.policy_net.eval()
        print("[RLRecommender] Model loaded.")
