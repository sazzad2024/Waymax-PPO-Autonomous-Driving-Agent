
import numpy as np
from stable_baselines3 import PPO
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from waymax_adapter import WaymaxGymEnv

def analyze_episode():
    print("Loading Model per analysis request...")
    model = PPO.load("waymax_ppo_model")
    
    dataset_path = "C:\\Users\\aalam23\\Documents\\My Code\\WaymoSim\\waymo_sample.tfrecord"
    env = WaymaxGymEnv(dataset_path=dataset_path, max_num_objects=32)
    
    print("Replaying Episode...")
    obs, info = env.reset()
    
    total_reward = 0
    steps = 0
    collision = False
    offroad = False
    
    # Store trajectory
    positions = []
    
    for i in range(90):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        # Check metrics from info
        # Note: 'info' in our adapter might not contain everything unless we put it there.
        # But we can check env.current_state metrics.
        
        metrics = env._jit_metrics(env.current_state)
        # Check collision (overlap)
        is_overlapping = bool(metrics['overlap'].value)
        is_offroad = bool(metrics['offroad'].value)
        
        if is_overlapping: collision = True
        if is_offroad: offroad = True
        
        # Get SDC position
        # sdc_mask = env.current_state.object_metadata.is_sdc
        # ... logic to extract x/y ...
        # Simplified: Just trust the reward/metrics for now.
        
        if terminated or truncated:
            print(f"Terminated at step {i}")
            break
            
    print("-" * 30)
    print(f"ANALYSIS RESULT:")
    print(f"Duration: {steps} steps ({steps/10.0} seconds)")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"COLLISION: {'YES' if collision else 'NO'}")
    print(f"OFF-ROAD:  {'YES' if offroad else 'NO'}")
    print("-" * 30)
    
    if collision:
        print(">> The agent likely crashed into another vehicle.")
    elif offroad:
        print(">> The agent likely drove off the road.")
    else:
        print(">> The agent drove safely!")

if __name__ == "__main__":
    analyze_episode()
