import os
import yaml
import gymnasium as gym
import torch
from torch.utils.tensorboard import SummaryWriter
from replay_buffer import ReplayBuffer
from agent import D3QNAgent

def main():
    # Loading configuration settings
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    env_cfg = config["env"]
    rl_cfg = config["rl"]
    
    env = gym.make(env_cfg["name"])
    
    agent = D3QNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr=rl_cfg["lr"],
        gamma=rl_cfg["gamma"]
    )
    
    buffer = ReplayBuffer(capacity=rl_cfg["buffer_capacity"])
    writer = SummaryWriter(log_dir=rl_cfg["log_dir"])
    
    epsilon = rl_cfg["epsilon_start"]
    total_steps = 0
    
    print(f"Starting Training on standard Gymnasium Environment: {env_cfg['name']}")
    print("Applying Balanced Reward Shaping")
    
    for episode in range(1, rl_cfg["max_episodes"] + 1):
        state, _ = env.reset()
        episode_reward = 0
        loss_val = 0.0
        updates_count = 0
        
        for step in range(rl_cfg["max_steps"]):
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Orientation Penalty
            if done:
                angle = next_state[4]       # Lander angle in radians
                if abs(angle) > 0.7854:     # Tilted > 45 degrees at end
                    reward -= 50.0
                if abs(angle) > 1.5708:     # Flipped upside down (>90 degrees) at end
                    reward -= 150.0
                
            # Out-of-Zone Terminal Landing Penalty 
            if done and not truncated:
                x_final = next_state[0]     # Normalized horizontal coordinate
                if abs(x_final) > 0.14286:
                    distance_normalized = abs(x_final) - 0.14286
                    zone_penalty = -100.0 - (distance_normalized * 250.0)
                    reward += zone_penalty
                    
            # Time-Wasting Penalty 
            if truncated:
                reward -= 100.0

            
            buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            total_steps += 1
            
            if total_steps > rl_cfg["warmup_steps"] and len(buffer) >= rl_cfg["batch_size"]:
                batch = buffer.sample(rl_cfg["batch_size"])
                loss_val += agent.update_policy(batch)
                updates_count += 1
                
            if total_steps % rl_cfg["target_update_freq"] == 0:
                agent.sync_target_network()
                
            if done:
                break
                
        # Updating epsilon exploration decay
        epsilon = max(rl_cfg["epsilon_end"], epsilon * rl_cfg["epsilon_decay"])
        
        avg_loss = (loss_val / updates_count) if updates_count > 0 else 0.0
        
        # Log metrics to TensorBoard
        writer.add_scalar("Reward/Episode", episode_reward, episode)
        writer.add_scalar("Epsilon/Decay", epsilon, episode)
        writer.add_scalar("Loss/Average", avg_loss, episode)
        writer.add_scalar("Steps/EpisodeLength", step + 1, episode)
        
        print(f"Episode {episode:3d}, Steps: {step+1:3d}, Reward: {episode_reward:7.2f}, Epsilon: {epsilon:.3f}, Loss: {avg_loss:.5f}")
        
        # Checkpoints
        if episode % 100 == 0 or episode == rl_cfg["max_episodes"]:
            os.makedirs("weights", exist_ok=True)
            torch.save(agent.policy_net.state_dict(), "weights/lunar_lander_d3qn.pth")
            print(f"Saved checkpoint model at Episode {episode}.")

    env.close()
    writer.close()
    print("Training process finished.")

if __name__ == "__main__":
    main()