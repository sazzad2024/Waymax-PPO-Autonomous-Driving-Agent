
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from waymax_adapter import WaymaxGymEnv

# Waymax Viz Tools
from waymax.visualization import viz, utils

def visualize_episode():
    dataset_path = "C:\\Users\\aalam23\\Documents\\My Code\\WaymoSim\\waymo_sample.tfrecord"
    env = WaymaxGymEnv(dataset_path=dataset_path, max_num_objects=32)
    
    # Reset
    obs, info = env.reset()
    
    frames = []
    fig, ax = plt.subplots(figsize=(10, 10))
    
    print("Loading Trained PPO Model...")
    from stable_baselines3 import PPO
    model = PPO.load("waymax_ppo_model")

    print("Running Simulation Loop with TRAINED POLICY...")

    # Config for viz (Vehicle Colors, Zoom, etc)
    viz_config = utils.VizConfig(
        show_agent_id=False,
        center_agent_idx=-1, # Center on SDC
        front_x=60,
        back_x=40,
        front_y=40,
        back_y=40
    )

    try:
        for i in range(80): 
            # Policy Action
            action, _ = model.predict(obs, deterministic=True)
            
            # Step
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Get Current Simulator State (The Truth)
            state = env.current_state
            
            # Render to Matplotlib
            ax.clear()
            viz.plot_simulator_state_matplotlib(
                ax, 
                state, 
                viz_config=viz_config,
                use_log_traj=False 
            )
            
            print(f"Rendered Step {i}")
            
            if terminated or truncated:
                print("Episode finished early.")
                break
                
        # To make animation simpler, let's just re-run the loop inside FuncAnimation
        # But we can't easily reset/step inside FuncAnimation without closures.
        # Let's use the pattern: 
        # 1. Collect all STATES first.
        # 2. Animate them later.
        
    except KeyboardInterrupt:
        print("User stopped.")
        
    print("Collecting States...")
    states = []
    env.reset()
    for i in range(80):
        # Policy Action
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        states.append(env.current_state)
        if term: 
            break
            
    print(f"Collected {len(states)} states. Generating Animation...")
    
    def update(frame_idx):
        ax.clear()
        state = states[frame_idx]
        viz.plot_simulator_state_matplotlib(
            ax, 
            state, 
            viz_config=viz_config,
            use_log_traj=False 
        )
        ax.set_title(f"Waymax Simulation - Step {frame_idx}")

    ani = animation.FuncAnimation(fig, update, frames=len(states), interval=100)
    
    output_file = "waymax_demo.gif"
    print(f"Saving to {output_file}...")
    ani.save(output_file, writer='pillow', fps=10)
    print("Done!")

if __name__ == "__main__":
    visualize_episode()
