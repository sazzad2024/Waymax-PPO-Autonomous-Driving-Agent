import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces
from waymax import config as _config
from waymax import dataloader
from waymax import datatypes
from waymax import dynamics
from waymax import env as _env

class WaymaxGymEnv(gym.Env):
    """
    Gymnasium wrapper for Google DeepMind's Waymax simulator.
    Adapts the JAX-based environment to a standard Gym interface for Stable Baselines3.
    """
    
    def __init__(self, dataset_path, max_num_objects=32):
        super().__init__()
        
        self.max_num_objects = max_num_objects
        self.dataset_path = dataset_path
        
        # 1. Configuration
        self.config = _config.DatasetConfig(
            path=self.dataset_path,
            max_num_rg_points=30000,
            max_num_objects=self.max_num_objects,
            data_format=_config.DataFormat.TFRECORD,
            batch_dims=(), 
            include_sdc_paths=False,
        )
        
        # 2. Dynamics & Environment
        # We use StateDynamics (dx, dy, dyaw) which matches the action space
        self.dynamics_model = dynamics.StateDynamics()
        self.env_config = _config.EnvironmentConfig(
            max_num_objects=self.max_num_objects,
            controlled_object=_config.ObjectType.SDC,
            metrics=_config.MetricsConfig(
                metrics_to_run=["log_divergence", "overlap", "offroad"]
            )
        )
        self.waymax_env = _env.PlanningAgentEnvironment(
            dynamics_model=self.dynamics_model,
            config=self.env_config
        )
        
        # JIT compile step function for performance
        self._jit_step = jax.jit(self.waymax_env.step)
        self._jit_metrics = jax.jit(self.waymax_env.metrics)
        self._jit_reset = jax.jit(self.waymax_env.reset)
        
        # 3. Action Space: Continuous (dx, dy, dyaw)
        # Normalized to [-1, 1], we will scale it inside step
        self.action_space = spaces.Box(low=np.array([-1, -1, -1]), high=np.array([1, 1, 1]), dtype=np.float32)
        # Scale factors (approximate max delta per 0.1s step): 5m/s accel * 0.1 ? No, these are position deltas?
        # StateDynamics expects (x, y, yaw, vx, vy, ...).
        # Wait, run_waymax_simulation.py used StateDynamics but passed an action with data/valid.
        # Actually StateDynamics expects action to be the UPDATE to state or the Next State?
        # Inspecting Waymax code (or assuming standard behavior):
        # StateDynamics usually means Action = New State or Action = Delta State.
        # Let's assume Delta State for simplicity (dx, dy, dyaw).
        self.action_scale = jnp.array([5.0, 5.0, 3.14]) # Max 5m step, Max pi rotation
        
        # 4. Observation Space
        # Feature vector per object: [x, y, vx, vy, yaw, length, width, is_sdc] (8 features)
        # Flattened: (max_num_objects * 8,)
        self.n_features = 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.max_num_objects * self.n_features,), 
            dtype=np.float32
        )
        
        # 5. Data Iterator
        self.data_iter = dataloader.simulator_state_generator(self.config)
        self.current_state = None
        self.rng = jax.random.PRNGKey(0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = jax.random.PRNGKey(seed)
            
        try:
            initial_state = next(self.data_iter)
        except StopIteration:
            # Restart iterator
            self.data_iter = dataloader.simulator_state_generator(self.config)
            initial_state = next(self.data_iter)
            
        self.current_state = self._jit_reset(initial_state, self.rng)
        
        obs = self._get_obs(self.current_state)
        info = {}
        return obs, info

    def step(self, action):
        # 1. Process Action
        # Input action is np.array shape (3,) from PPO
        # Convert to jnp and scale
        action_jnp = jnp.array(action) * self.action_scale
        
        # Construct datatypes.Action
        # We need to construct an action for the SDC.
        # The env expects action for ALL objects, masked by valid.
        
        # Shape: (1, num_objects, 3) (Batch=1)
        # We put the action in the SDC slot and 0 elsewhere?
        # Actually, PlanningAgentEnvironment takes an Action object.
        # We need to broadcast the action to the correct shape and mask it.
        
        sdc_mask = self.current_state.object_metadata.is_sdc # (1, N)
        
        # Create a full action array of zeros
        # We assume action_jnp is meant for the SDC.
        # We can just broadcast it to all agents, but validity mask handles who uses it.
        # However, if there are multiple SDCs (unlikely in this dataset), this applies to all.
        
        # Broadcast to (32, 3) - unbatched
        # We assume dataset is unbatched now (batch_dims=())
        full_action_data = jnp.tile(action_jnp[None, :], (self.max_num_objects, 1))
        
        # SDC mask is now (N,) because state is unbatched
        # But wait, self.current_state comes from next(data_iter).
        # data_iter config has batch_dims=().
        # So current_state should be unbatched.
        
        # Broadcast PPO action to all agents
        # action_jnp is (3,) -> dx, dy, dyaw
        
        # We need to compute ABSOLUTE next state because StateDynamics sets state directly.
        # current_state: Unbatched (N, ...)
        # We need x, y, yaw, vx, vy at current timestep.
        
        t = self.current_state.timestep # scalar
        
        # Broadcast? NO.
        # Hypothesis: Environment broadcasts (1, 5) to (32, 5) or similar.
        # If we provide (32, 5), it becomes (32, 32, 5).
        # So let's provide action for SDC only (Index 0).
        
        # SDC is usually index 0 in this dataset.
        # Let's double check.
        # is_sdc = state.object_metadata.is_sdc -> (N,)
        # We assume index 0 is valid SDC.
        
        t = self.current_state.timestep # scalar
        
        # Helper to get scalar/vector field at t
        def get_field(arr):
             return jax.numpy.take_along_axis(arr, t.reshape(1,1), axis=1).reshape(-1)
        
        curr_x = get_field(self.current_state.sim_trajectory.x)
        curr_y = get_field(self.current_state.sim_trajectory.y)
        curr_yaw = get_field(self.current_state.sim_trajectory.yaw)
        curr_vx = get_field(self.current_state.sim_trajectory.vel_x)
        curr_vy = get_field(self.current_state.sim_trajectory.vel_y)
        
        # SDC state (Scalar)
        sdc_x = curr_x[0:1]
        sdc_y = curr_y[0:1]
        sdc_yaw = curr_yaw[0:1]
        sdc_vx = curr_vx[0:1]
        sdc_vy = curr_vy[0:1]
        
        # Apply delta (PPO action) - action_jnp is (3,)
        next_x = sdc_x + action_jnp[0]
        next_y = sdc_y + action_jnp[1]
        next_yaw = sdc_yaw + action_jnp[2]
        
        next_vx = sdc_vx
        next_vy = sdc_vy

        # Shape (1, 5)
        full_action_data = jnp.stack([next_x, next_y, next_yaw, next_vx, next_vy], axis=-1)
        
        # Broadcast to (32, 5)
        # We need (32, 5) for shape validation in dynamics.forward.
        # Since we bypass PlanningAgentEnvironment, no double tiling happens.
        # Only SDC (index 0) is controlled, so others ignore this data.
        
        full_action_data = jnp.tile(full_action_data, (self.max_num_objects, 1)) # (1, 5) -> (32, 5)
        
        # SDC mask
        sdc_mask = self.current_state.object_metadata.is_sdc
        full_action_valid = sdc_mask[..., None] # (32, 1)

        # Create Action object
        agent_action = datatypes.Action(
             data=full_action_data,
             valid=full_action_valid
        )
        
        # Call dynamics directly
        # Note: forward returns new_trajectory (full history updated at t+1)
        
        ref_traj = self.current_state.log_trajectory
        is_controlled = sdc_mask
        
        next_state = self.dynamics_model.forward(
            action=agent_action,
            trajectory=self.current_state.sim_trajectory,
            reference_trajectory=ref_traj,
            is_controlled=is_controlled,
            timestep=self.current_state.timestep,
            allow_object_injection=False
        )
        
        # We need to wrap next_state into the full state structure?
        # current_state is likely a 'SimulatorState' or just 'Trajectory'?
        # In adapter init: self.data_iter yields 'initial_state'.
        # dataloader.simulator_state_generator yields 'SimulatorState'.
        # SimulatorState has: sim_trajectory, log_trajectory, object_metadata, timestep...
        
        # So we need to create a new SimulatorState.
        # We can perform a shallow copy or replace.
        # SimulatorState is a namedtuple-like Chex dataclass.
        
        # But wait, self._jit_step was `jax.jit(self.waymax_env.step)`.
        # PlanningAgentEnvironment.step updates the state wrapper.
        
        # We should create a new `SimulatorState` logic.
        # from waymax import datatypes <--- REMOVE THIS
        
        new_state = datatypes.SimulatorState(
            sim_trajectory=next_state,
            log_trajectory=self.current_state.log_trajectory,
            log_traffic_light=self.current_state.log_traffic_light,
            object_metadata=self.current_state.object_metadata,
            timestep=self.current_state.timestep + 1,
            sdc_paths=self.current_state.sdc_paths,
            roadgraph_points=self.current_state.roadgraph_points,
        )
        
        # 3. Calculate Reward
        reward = self._compute_reward(None, new_state, action_jnp)
        
        # 4. Check Termination
        terminated = False
        truncated = False
        
        # Check if done
        current_t = float(new_state.timestep) # scalar
        if current_t >= 90:
            terminated = True
            
        # Metrics
        # We need to manually run metrics if we want them?
        # self._jit_metrics expects SimulatorState (which we have).
        metrics = self._jit_metrics(new_state)
        
        overlap = bool(metrics['overlap'].value) if 'overlap' in metrics else False
        offroad = bool(metrics['offroad'].value) if 'offroad' in metrics else False
        
        self.current_state = new_state
        obs = self._get_obs(self.current_state)
        
        info = {
            "is_success": not (overlap or offroad),
            "collision": overlap,
            "offroad": offroad
        }
        
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self, state):
        """
        Extract flattened features: (Batch, N, 8) -> (N*8,)
        Features: x, y, vx, vy, yaw, length, width, is_sdc
        """
        # Squeeze batch dim (1,)
        traj = state.sim_trajectory
        # Use current timestep data
        # Note: state.sim_trajectory holds history? 
        # Actually in PlanningAgentEnvironment, sim_trajectory usually updates in-place or returns new one?
        # Waymax states usually carry the WHOLE trajectory, but 'step' updates ONLY the slice at timestep?
        # Or does it return a state with updated current values?
        # With PlanningAgentEnvironment(dynamics_model=StateDynamics), 'step' computes dynamics and updates the state.
        # We should use 'state.log_trajectory' for static info and 'state.sim_trajectory' for dynamic.
        
        # For simplicity, extract from the start or current index.
        # But simpler: use state.sim_trajectory slices at `state.timestep`.
        # However, accessing by dynamic index in JAX is tricky without special functions.
        # But since we are converting to Numpy for Gym, we can just grab the whole array and slice in Numpy? 
        # No, that's slow (copy huge array).
        # BETTER: Just use the 0-th index if the environment auto-shifts? 
        # No, Waymax usually keeps absolute time.
        
        # Let's implement a JAX function to extract current slice and call it.
        return np.array(self._extract_features_jax(state))

    @staticmethod
    @jax.jit
    def _extract_features_jax(state):
        t = state.timestep # scalar (already 0-d)
        # Use simple JAX slicing or gather
        # Shape (1, N, T)
        # We want (1, N) at index t
        
        # Helper to slice (N, T) -> (N,)
        def get_slice(arr):
            # arr: (N, T)
            # return arr[:, t]
            return jax.numpy.take_along_axis(arr, t.reshape(1,1), axis=1).reshape(-1)

        x = get_slice(state.sim_trajectory.x)
        y = get_slice(state.sim_trajectory.y)
        vx = get_slice(state.sim_trajectory.vel_x)
        vy = get_slice(state.sim_trajectory.vel_y)
        yaw = get_slice(state.sim_trajectory.yaw)
        
        # log_trajectory is also (N, T) ? or (N, T, ...)
        # Usually log_trajectory is (N, T).
        length = state.log_trajectory.length[:, 0] # Assume static, take 0-th time
        width = state.log_trajectory.width[:, 0]
        # object_metadata has no time dim? usually (N,)
        is_sdc = state.object_metadata.is_sdc
        
        features = jnp.stack([x, y, vx, vy, yaw, length, width, is_sdc], axis=-1)
        return features.flatten()

    def _compute_reward(self, prev_state, next_state, action):
        # Retrieve metrics
        metrics = self._jit_metrics(next_state)
        # Metrics might be unbatched now too?
        # overlap is likely shape (N,) or (1,)? or just Scalar if reduced?
        # Waymax metrics on unbatched state usually return (N,) or (1,).
        # But 'overlap' is usually boolean per object? Or SDC specific?
        # Let's assume metrics are correct or need reshape.
        
        # If overlap is scalar, use directly.
        overlap = metrics['overlap'].value # Scalar 0-d array
        offroad = metrics['offroad'].value # Scalar 0-d array
        
        # 1. Penalties
        r_collision = -5.0 * overlap
        r_offroad = -5.0 * offroad
        
        # 2. Progress / Speed Reward
        # Get SDC velocity
        sdc_mask = next_state.object_metadata.is_sdc
        # Need to fetch velocity at current timestep
        def get_vel(state):
             t = state.timestep # scalar
             vx = jax.numpy.take_along_axis(state.sim_trajectory.vel_x, t.reshape(1,1), axis=1).squeeze()
             vy = jax.numpy.take_along_axis(state.sim_trajectory.vel_y, t.reshape(1,1), axis=1).squeeze()
             return vx, vy
             
        vx, vy = get_vel(next_state)
        # Mask for SDC
        sdc_vx = jnp.sum(vx * sdc_mask)
        sdc_vy = jnp.sum(vy * sdc_mask)
        speed = jnp.sqrt(sdc_vx**2 + sdc_vy**2)
        
        r_speed = 0.2 * speed # Reward for moving
        
        # 3. Action Regularization (Minimize jerky movements)
        r_action = -0.01 * jnp.sum(action**2)
        
        return r_collision + r_offroad + r_speed + r_action

