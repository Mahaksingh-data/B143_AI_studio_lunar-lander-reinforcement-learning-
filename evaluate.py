import yaml
import gymnasium as gym
import torch
import pygame
import math
import random
from agent import D3QNAgent

# Unified Global State Dictionary for HUD Tracking
global_state = {
    "obs": None,
    "score": 0.0,
    "finished": False,
    "final_x": 0.0,
    "display_score": 0.0,
    "status_str": "DESCENT PHASE",
    "status_color": (56, 189, 248),   
    "alignment_str": "ANALYZING DESCENT PATH...",
    "alignment_color": (241, 245, 249)
}

# Backgorund Stars
random.seed(1337) 
stars_field = []
for _ in range(150):
    sx = random.randint(0, 600)  
    sy = random.randint(0, 400)
    size = random.choice([1, 1, 2])
    color = random.choice([
        (255, 255, 255),  
        (255, 253, 212),  
        (215, 240, 255)   
    ])
    stars_field.append((sx, sy, size, color))

# Custom Pygame hooks
original_draw_rect = pygame.draw.rect
original_draw_polygon = pygame.draw.polygon
original_display_flip = pygame.display.flip

def custom_draw_rect(*args, **kwargs):
    if len(args) > 1 and (args[1] == (255, 255, 255) or args[1] == (255, 255, 255, 255)):
        args = list(args)
        args[1] = (65, 65, 70)  
        args = tuple(args)
    return original_draw_rect(*args, **kwargs)

def custom_draw_polygon(*args, **kwargs):
    if len(args) > 1 and (args[1] == (255, 255, 255) or args[1] == (255, 255, 255, 255)):
        args = list(args)
        args[1] = (65, 65, 70) 
        args = tuple(args)
    return original_draw_polygon(*args, **kwargs)

def draw_avionics_hud(surface):
    global global_state
    if global_state["obs"] is None:
        return

    # Font systems
    if not pygame.font.get_init():
        pygame.font.init()
    
    font = pygame.font.SysFont("Consolas", 13, bold=True)
    title_font = pygame.font.SysFont("Consolas", 14, bold=True)

    # Cohesive HUD card in the top-center
    card_w = 360
    card_h = 95
    card_x = (surface.get_width() - card_w) // 2
    card_y = 15

    hud_surf = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
    pygame.draw.rect(hud_surf, (15, 23, 42, 210), (0, 0, card_w, card_h), border_radius=8)  # slate translucent
    pygame.draw.rect(hud_surf, global_state["status_color"], (0, 0, card_w, card_h), 2, border_radius=8)

    # Panel Title
    title = title_font.render("Mission Control Monitor", True, (241, 245, 249))
    hud_surf.blit(title, (15, 10))

    # Flight Status
    status_lbl = font.render("STATUS   : ", True, (148, 163, 184))
    status_val = font.render(global_state["status_str"], True, global_state["status_color"])
    hud_surf.blit(status_lbl, (15, 34))
    hud_surf.blit(status_val, (105, 34))

    # Alignment Metrics
    align_lbl = font.render("POSITION : ", True, (148, 163, 184))
    align_val = font.render(global_state["alignment_str"], True, global_state["alignment_color"])
    hud_surf.blit(align_lbl, (15, 52))
    hud_surf.blit(align_val, (105, 52))

    # Modified Score Output
    score_lbl = font.render("SCORE    : ", True, (148, 163, 184))
    score_val = font.render(f"{global_state['display_score']:.2f}", True, global_state["status_color"])
    hud_surf.blit(score_lbl, (15, 70))
    hud_surf.blit(score_val, (105, 70))

    surface.blit(hud_surf, (card_x, card_y))

def custom_display_flip():
    surface = pygame.display.get_surface()
    if surface is not None:
        # Dynamically rendering stars
        for sx, sy, size, color in stars_field:
            if 0 <= sx < surface.get_width() and 0 <= sy < surface.get_height():
                pixel_color = surface.get_at((sx, sy))
                if pixel_color[0] < 10 and pixel_color[1] < 10 and pixel_color[2] < 10:
                    pygame.draw.circle(surface, color, (sx, sy), size)

        # Render Overlay HUD Card
        draw_avionics_hud(surface)
        
    original_display_flip()

# Applying standard overrides
pygame.draw.rect = custom_draw_rect
pygame.draw.polygon = custom_draw_polygon
pygame.display.flip = custom_display_flip


def main():
    global global_state
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    env = gym.make(config["env"]["name"], render_mode="human")
    
    agent = D3QNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr=0.0,
        gamma=1.0
    )
    
    try:
        agent.policy_net.load_state_dict(torch.load("weights/lunar_lander_d3qn.pth", map_location=torch.device("cpu")))
        agent.policy_net.eval()
        print("Model parameters loaded successfully.")
    except FileNotFoundError:
        print("Error:'Weights/lunar_lander_d3qn.pth' is not found. Please run train.py first.")
        env.close()
        return

    print("Initiating evaluation loops...")
    for episode in range(1, 6):
        state, _ = env.reset()
        
        # Resetting telemetry monitor variables
        global_state["obs"] = state
        global_state["score"] = 0.0
        global_state["finished"] = False
        global_state["final_x"] = 0.0
        global_state["display_score"] = 0.0
        global_state["status_str"] = "Descent Phase"
        global_state["status_color"] = (56, 189, 248)
        global_state["alignment_str"] = "Analysing Descent Path"
        global_state["alignment_color"] = (241, 245, 249)
        
        done = False
        episode_reward = 0
        
        while not done:
            action = agent.select_action(state, epsilon=0.0)  # Exploitation only
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            
            # Active step calculations
            global_state["obs"] = state
            global_state["score"] = episode_reward
            
            x = state[0]
            leg1 = state[6]
            leg2 = state[7]
            
            if not global_state["finished"]:
                if (leg1 == 1.0 and leg2 == 1.0) or done:
                    global_state["finished"] = True
                    global_state["final_x"] = x
                    
                    # Target Boundary check
                    if abs(x) <= 0.14286:
                        global_state["status_str"] = "Correct Landing"
                        global_state["status_color"] = (16, 185, 129)  
                        global_state["alignment_str"] = "Alignment: Good"
                        global_state["alignment_color"] = (16, 185, 129)
                        global_state["display_score"] = episode_reward
                    else:
                        distance_normalized = abs(x) - 0.14286
                        distance_meters = distance_normalized * 10.0
                        nearest_side = "Left Flag" if x < 0 else "Right Flag"
                        
                        global_state["status_str"] = "Critical Error"
                        global_state["status_color"] = (239, 68, 68) 
                        global_state["alignment_str"] = f"OUTSIDE: {distance_meters:.1f}m FROM {nearest_side}"
                        global_state["alignment_color"] = (239, 68, 68)
                        
                        # Distance penalization calculation
                        penalty_score = -100.0 - (distance_normalized * 1000.0)
                        global_state["display_score"] = penalty_score
                else:
                    # Active running positive score
                    global_state["display_score"] = episode_reward
                    
        # Log terminal output metrics
        x_final = global_state["final_x"]
        if abs(x_final) <= 0.14286:
            print(f"Evaluation Episode {episode} finished. Reward: {episode_reward:.2f} (Correct Landing)")
        else:
            distance_normalized = abs(x_final) - 0.14286
            distance_meters = distance_normalized * 10.0
            penalty_score = -100.0 - (distance_normalized * 1000.0)
            nearest_side = "Left" if x_final < 0 else "Right"
            print(f"Evaluation Episode {episode} finished. Reward: {penalty_score:.2f} (Critical Error - Landed {distance_meters:.1f}m outside {nearest_side} flag)")
            
    env.close()

if __name__ == "__main__":
    main()