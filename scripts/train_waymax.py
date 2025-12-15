import gymnasium as gym
from stable_baselines3 import PPO
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from waymax_adapter import WaymaxGymEnv
import datetime

def train_waymax():
    # Path to the data we found earlier
    dataset_path = "c:\\Users\\aalam23\\Documents\\My Code\\WaymoSim\\waymo_sample.tfrecord"
    
    # 1. Initialize the Adapter
    print("Initializing Waymax JAX Environment...")
    env = WaymaxGymEnv(dataset_path)
    
    # 2. Setup PPO
    # We use a smaller learning rate because real data is noisy
    model = PPO("MlpPolicy", env,
                policy_kwargs=dict(net_arch=[128, 128]), # Smaller brain for faster iteration
                learning_rate=3e-4,
                n_steps=1024,
                batch_size=64,
                n_epochs=5,
                gamma=0.95,
                verbose=1,
                tensorboard_log="waymax_ppo/")

    print("Starting PPO training on REAL WAYMO DATA...")
    print(f"Dataset: {dataset_path}")
    
    # 3. Train
    # 100,000 steps should be enough for basic collision avoidance
    model.learn(total_timesteps=int(100000))
    
    print("Training finished.")
    model.save("waymax_ppo_model")

if __name__ == "__main__":
    try:
        train_waymax()
    except Exception as e:
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
            print("Error logged to error_log.txt")
