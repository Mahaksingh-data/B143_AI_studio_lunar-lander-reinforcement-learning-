import torch
import torch.nn as nn
import numpy as np
import random

class DuelingDQNNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DuelingDQNNetwork, self).__init__()
        
        # Shared feature representation layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # Dueling streams
        self.value_stream = nn.Linear(128, 1)
        self.advantage_stream = nn.Linear(128, action_dim)

    def forward(self, state):
        features = self.feature_layer(state)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combining using subtractive mean advantage mapping
        q_values = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return q_values


class D3QNAgent:
    def __init__(self, state_dim, action_dim, lr, gamma):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        # Main network
        self.policy_net = DuelingDQNNetwork(state_dim, action_dim)
         # Target network
        self.target_net = DuelingDQNNetwork(state_dim, action_dim)
        # Initializing target network with same weights
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        # Optimizer
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def select_action(self, state, epsilon):
         # Epsilon-greedy strategy
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        # No gradient needed during action selection
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            return torch.argmax(q_values).item()

    def update_policy(self, batch):
        states, actions, rewards, next_states, dones = batch
        
        # Predicted Q values for current states
        q_values = self.policy_net(states)
        state_action_values = q_values.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        
        # Double DQN Target evaluation
        with torch.no_grad():
            # Policy network to select the next action
            next_state_actions = torch.argmax(self.policy_net(next_states), dim=-1)
            # Target network to retrieve Q value estimates
            next_q_values = self.target_net(next_states)
            next_state_values = next_q_values.gather(1, next_state_actions.unsqueeze(-1)).squeeze(-1)
            
            expected_state_action_values = rewards + (self.gamma * next_state_values * (1.0 - dones))
        # Compute loss between predicted Q and target Q
        loss = self.loss_fn(state_action_values, expected_state_action_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()

    def sync_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())