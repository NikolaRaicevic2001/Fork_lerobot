#!/usr/bin/env python3

"""
Script to launch multiple Nautilus pods with different random seeds.

This script can be run with command-line arguments:
./launch_nautilus_pods.py --algo td3 --robot xarm6_robotiq --env-id PickCube-v1 --exp-suffix test --online-learning-timesteps 1_000_000

Features:
- Container-specific configuration via JSON file
- Multiple algorithms and parameters per pod/job
- Different instantiations of the same algorithm with different random seeds per container
- Automatic splitting of large container configurations across multiple jobs/pods (nsplit parameter)

Example with container splitting:
./launch_nautilus_pods.py --container-config-file nautilus_configs/container_configs_pathsAB.json --nsplit 3 --repeat 2 --jobs
  -> Splits 24 containers across 3 jobs (8 containers each), repeated 2 times = 6 total jobs

Example with repeats only:
./launch_nautilus_pods.py --algo SAC --repeat 3
  -> Launches 3 pods with the same configuration but different random seeds
"""

import json
import os
import signal
import sys
import threading
import time
import yaml
import random
import subprocess
import tempfile
import tyro
from datetime import datetime
from itertools import product
from dataclasses import dataclass, field
from typing import Optional, Annotated, List, Dict, Any


@dataclass
class NautilusPodConfig:
    """Configuration for launching Nautilus pods with different random seeds."""
    
    algo: Annotated[Optional[str], 
                    tyro.conf.arg(
                        name="algo", 
                        help="Algorithm to use - e.g., SAC, TD3, CQL, CALQL, MCQ, BC_DET, BC_GAUSS, ACT, ACT_TD3, DUMMY, SCRIPT (default: SAC)",
                        aliases=["-a"]
                    )] = None
    
    robot: Annotated[Optional[str], 
                    tyro.conf.arg(
                        name="robot", 
                        help="Robot to use, e.g., xarm6_robotiq, panda (default: xarm6_robotiq)",
                        aliases=["-r"]
                    )] = None
    
    env_id: Annotated[Optional[str], 
                    tyro.conf.arg(
                        name="env_id", 
                        help="Environment ID, e.g., PickCube-v1 (default: PickCube-v1)",
                        aliases=["-e"]
                    )] = None
    
    exp_suffix: Annotated[str, 
                        tyro.conf.arg(
                            name="exp_suffix", 
                            help="Suffix for the experiment name (e.g., 'newnets_fixed_long')",
                            aliases=["-x"]
                        )] = ""
    
    online_learning_timesteps: Annotated[Optional[str], 
                              tyro.conf.arg(
                                  name="online_learning_timesteps", 
                                  help="Total online learning timesteps, e.g., 1_000_000 (default: 1_000_000)",
                                  aliases=["-ton"]
                              )] = None

    offline_learning_grad_steps: Annotated[Optional[str], 
                              tyro.conf.arg(
                                  name="offline_learning_grad_steps", 
                                  help="Total offline learning gradient steps, e.g., 100_000 (default: 100_000)",
                                  aliases=["-toff"]
                              )] = None
    
    branch: Annotated[str, 
                    tyro.conf.arg(
                        name="branch", 
                        help="Git branch to use for the experiment",
                        aliases=["-b"]
                    )] = "main"
    
    repeat: Annotated[int, 
                      tyro.conf.arg(
                          name="repeat", 
                          help="Number of times to repeat the experiment with different random seeds",
                          aliases=["--repeat", "-nr"]
                      )] = 1
    
    num_containers: Annotated[int, 
                             tyro.conf.arg(
                                 name="num_containers", 
                                 help="Number of containers per pod/job",
                                 aliases=["-nc", "-n"]
                             )] = 1

    jobs: Annotated[bool, 
                    tyro.conf.arg(
                        name="jobs", 
                        help="Whether to launch jobs instead of pods",
                        aliases=["-j"]
                    )] = False
    
    save_models: Annotated[bool, 
                          tyro.conf.arg(
                              name="save_models", 
                              help="Whether to save models to persistent volume",
                              aliases=["-s"]
                          )] = False

    yaml_file: Optional[str] = None
    """YAML kubernetes config file to use as template"""
    
    wandb_entity: str = "ucsd_erl"
    """Wandb entity (team) name"""
    
    wandb_project: str = "rainbow-demorl-final"
    """Wandb project name"""
    
    extra: str = ""
    """Extra command line arguments to pass to the training script, which will override default values.
       Format: '--arg1 value1 --arg2 value2' or '--arg1=value1 --arg2=value2'.
       Note: For boolean arguments, use --no-arg1 to set to False and --arg1 to set to True."""
    
    container_config_file: Annotated[Optional[str], 
                                   tyro.conf.arg(
                                       name="container_config_file", 
                                       help="Path to JSON file containing container-specific configuration",
                                       aliases=["--container-config-file", "-cc"]
                                   )] = None
    
    nsplit: Annotated[int, 
                      tyro.conf.arg(
                          name="nsplit", 
                          help="Number of jobs/pods to split container config across (only used with container_config_file)",
                          aliases=["--nsplit", "-ns"]
                      )] = 1
    
    script_cmd: Annotated[Optional[str], 
                         tyro.conf.arg(
                             name="script_cmd", 
                             help="Command to run a custom script (e.g., 'python test_script.py --arg value')",
                             aliases=["--script-cmd", "-sc"]
                         )] = None

    env_ids: Annotated[Optional[str], 
                       tyro.conf.arg(
                           name="env_ids", 
                           help="Comma-separated list of env IDs for sweep (e.g., PickCube-v1,StackCube-v1). Overrides --env-id.",
                           aliases=["--env-ids", "-es"]
                       )] = None

    robots_list: Annotated[Optional[str], 
                           tyro.conf.arg(
                               name="robots_list", 
                               help="Comma-separated list of robots for sweep (e.g., xarm6_robotiq,panda). Overrides --robot.",
                               aliases=["--robots", "-rs"]
                           )] = None

    namespace_pod_limit: Annotated[int, 
                                   tyro.conf.arg(
                                       name="namespace_pod_limit", 
                                       help="Max total active pods allowed in the namespace (shared with other users). "
                                            "Jobs exceeding this are submitted as suspended and unsuspended as pods finish. "
                                            "0 = no limit (legacy behavior).",
                                       aliases=["-nl"]
                                   )] = 200

    max_concurrent: Annotated[int, 
                              tyro.conf.arg(
                                  name="max_concurrent", 
                                  help="Max of OUR jobs running concurrently, independent of namespace limit. "
                                       "0 = only limited by namespace_pod_limit.",
                                  aliases=["-mc"]
                              )] = 0


@dataclass
class ContainerSpec:
    """Specification for a single container in a pod/job."""
    name: str
    algorithm: str
    robot: str
    env_id: str
    seed: int
    online_learning_timesteps: str
    offline_learning_grad_steps: str
    exp_name: str
    run_name: str
    branch: str
    wandb_entity: str
    wandb_project: str
    extra_args: str = ""
    save_models: bool = False
    container_suffix: str = ""
    script_cmd: Optional[str] = None
    exp_suffix: str = ""
    env_ids: List[str] = field(default_factory=list)
    robots: List[str] = field(default_factory=list)
    """Optional suffix to append to the container name and wandb group name for unique identification"""
    
    def _parse_extra_args(self) -> dict:
        """Parse extra command arguments string into a dictionary."""
        extra_args_dict = {}
        if self.extra_args:
            for arg in self.extra_args.split():
                if arg.startswith('--'):
                    key = arg[2:]  # Remove leading --
                    if '=' in key:
                        key, value = key.split('=', 1)
                        extra_args_dict[key] = value
                    elif key.startswith('no-'):
                        # Handle --no- prefix for boolean arguments (set to False)
                        key = key[3:]  # Remove 'no-' prefix
                        extra_args_dict[key] = False
                    else:
                        # Next argument might be a value or another flag
                        extra_args_dict[key] = True
                elif extra_args_dict:
                    # If the previous item was a key, and this isn't a flag, it's a value
                    last_key = list(extra_args_dict.keys())[-1]
                    if extra_args_dict[last_key] is True:  # Only update if it was a placeholder
                        extra_args_dict[last_key] = arg
        return extra_args_dict

    def _build_train_cmd(self, env_id: str, robot: str, extra_args_dict: dict,
                         wandb_group: str, run_name: str, timestamp_log: str) -> str:
        """Build a single train.py command for one (env_id, robot) pair."""
        wandb_args = {
            'wandb-entity': self.wandb_entity,
            'wandb-project-name': self.wandb_project,
            'exp_name': run_name,
            'wandb_group': wandb_group,
            'track': True,
        }
        cmd_args = {
            **wandb_args,
            'algorithm': self.algorithm,
            'env-id': env_id,
            'robot': robot,
            'control_mode': 'pd_joint_vel',
            'seed': str(self.seed),
            'num-envs': '64',
            'training-freq': '64',
            'learning-starts': '7000',
            'num-eval-steps': '100',
            'eval-freq': '10_000',
            'online-learning-timesteps': self.online_learning_timesteps,
            'offline-learning-grad-steps': self.offline_learning_grad_steps,
            'wandb-video-freq': '2',
            'print-info': True,
        }
        cmd_args.update(extra_args_dict)

        args_str = ' '.join([f'--{k} {v}' if v is not True and v is not False else (f'--{k}' if v is True else f'--no-{k}') for k, v in cmd_args.items()])
        env_short = env_id.split('-')[0].lower()
        log_suffix = f"{env_short}-{robot}"
        return f'''echo y | python rainbow_demorl/train.py {args_str} \\
                        > /pers_vol/dwait/logs/{timestamp_log}-rainbow-{self.algorithm}-{log_suffix}.log'''

    def get_env_robot_combinations(self) -> List[tuple]:
        """Return the list of (env_id, robot) pairs this container will run.
        Falls back to the single (self.env_id, self.robot) when no sweep lists are set."""
        if self.env_ids and self.robots:
            return list(product(self.env_ids, self.robots))
        elif self.env_ids:
            return [(e, self.robot) for e in self.env_ids]
        elif self.robots:
            return [(self.env_id, r) for r in self.robots]
        return [(self.env_id, self.robot)]

    def generate_command(self) -> str:
        """Generate the command based on the algorithm and parameters."""
        timestamp_log = "$(date +%Y-%m-%d_%H-%M-%S)"
        
        git_config_command = '''git config --global url."https://${GIT_ACCESS_TOKEN}@github.com/".insteadOf "https://github.com/"'''
        git_commands = f'''{git_config_command} && git fetch origin {self.branch} && git reset --hard origin/{self.branch}'''
        install_command = "pip install -e ."

        copy_saved_models_command = ":"
        if self.save_models:
            copy_saved_models_command = f'''printf "\nCopying saved models and buffers to persistent volume..." && \\
                                        mkdir -p /pers_vol/dwait/saved_models/ && \\
                                        mkdir -p /pers_vol/dwait/saved_buffers/ && \\
                                        cp -r runs/ /pers_vol/dwait/saved_models/ || true && \\
                                        cp -r demos/{self.env_id}/rl_buffer/ /pers_vol/dwait/saved_buffers/ || true'''
        
        extra_args_dict = self._parse_extra_args()
        
        if self.algorithm == "DUMMY":
            main_cmd = "sleep 21600"
        elif self.algorithm == "SCRIPT":
            if self.script_cmd:
                main_cmd = f'''{self.script_cmd}'''
            else:
                raise ValueError("SCRIPT algorithm requires --script-cmd parameter")
        else:
            combos = self.get_env_robot_combinations()
            train_cmds = []
            for combo_env_id, combo_robot in combos:
                combo_exp_name = generate_experiment_name(combo_env_id, combo_robot, self.algorithm, self.exp_suffix)
                wandb_group = combo_exp_name
                if self.container_suffix:
                    wandb_group = f"{combo_exp_name}_{self.container_suffix}"

                env_short = combo_env_id.split('-')[0].lower()
                suffix_part = f"_{self.exp_suffix}" if self.exp_suffix else ""
                run_name = f"{env_short}_{combo_robot}_{self.algorithm}{suffix_part}_seed{self.seed}"

                cmd = self._build_train_cmd(
                    combo_env_id, combo_robot, extra_args_dict,
                    wandb_group, run_name, timestamp_log
                )
                train_cmds.append(cmd)
            main_cmd = ' && \\\n                '.join(train_cmds)
        
        return f'''{git_commands} && \\
                {install_command} && \\
                {main_cmd} && \\
                {copy_saved_models_command}'''
    
    def to_k8s_container_config(self) -> Dict[str, Any]:
        """Convert to Kubernetes container configuration."""
        return {
            'name': self.name,
            'image': 'dhbhatt/rainbow-demorl:latest',
            'command': ['/bin/bash', '-c'],
            'args': [self.generate_command()],
            'env': [
                {
                    'name': 'WANDB_API_KEY',
                    'valueFrom': {
                        'secretKeyRef': {
                            'name': 'wandb-secret',
                            'key': 'api-key'
                        }
                    }
                },
                {
                    'name': 'GIT_ACCESS_TOKEN',
                    'valueFrom': {
                        'secretKeyRef': {
                            'name': 'github-token-dwait',
                            'key': 'GIT_ACCESS_TOKEN'
                        }
                    }
                }
            ],
            'volumeMounts': [
                {
                    'mountPath': '/pers_vol',
                    'name': 'db-cephfs-volume'
                }
            ],
            'resources': {
                'limits': {
                    'nvidia.com/gpu': '1',
                    'memory': '8.5G',
                    'cpu': '2.2',
                    'ephemeral-storage': '30G',
                },
                'requests': {
                    'nvidia.com/gpu': '1',
                    'memory': '7.2G',
                    'cpu': '2.0',
                    'ephemeral-storage': '30G',
                }
            }
        }


class NautilusResource:
    """Base class for Nautilus Kubernetes resources (Pods/Jobs)."""
    
    def __init__(self, name: str, containers: List[ContainerSpec], is_job: bool = False):
        self.name = name
        self.containers = containers
        self.is_job = is_job
    
    def generate_yaml_config(self, template_file: str, suspend: bool = False,
                             queue_group_label: Optional[str] = None) -> str:
        """Generate YAML configuration from template."""
        with open(template_file, 'r') as f:
            config = yaml.safe_load(f)
        
        # Update metadata
        config['metadata']['name'] = self.name
        
        if queue_group_label:
            if 'labels' not in config['metadata']:
                config['metadata']['labels'] = {}
            config['metadata']['labels']['rainbow-queue-group'] = queue_group_label

        # Update containers
        container_configs = [container.to_k8s_container_config() for container in self.containers]
        
        if self.is_job:
            config['spec']['backoffLimit'] = 25
            if suspend:
                config['spec']['suspend'] = True
            config['spec']['template']['spec']['containers'] = container_configs
        else:
            config['spec']['containers'] = container_configs
        
        # Write to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file)
            return temp_file.name
    
    def launch(self, template_file: str, suspend: bool = False,
               queue_group_label: Optional[str] = None) -> bool:
        """Launch the pod/job using kubectl."""
        temp_file_path = self.generate_yaml_config(template_file, suspend=suspend,
                                                   queue_group_label=queue_group_label)
        
        try:
            subprocess.run(['kubectl', 'apply', '-f', temp_file_path], check=True)
            resource_type = "job" if self.is_job else "pod"
            state = " (suspended)" if suspend else ""
            print(f"Successfully launched {resource_type}{state}: {self.name}")
            return True
        except subprocess.CalledProcessError as e:
            resource_type = "job" if self.is_job else "pod"
            print(f"Failed to launch {resource_type} {self.name}: {e}")
            return False
        finally:
            os.unlink(temp_file_path)


class NautilusPod(NautilusResource):
    """Nautilus Pod resource."""
    
    def __init__(self, name: str, containers: List[ContainerSpec]):
        super().__init__(name, containers, is_job=False)


class NautilusJob(NautilusResource):
    """Nautilus Job resource."""
    
    def __init__(self, name: str, containers: List[ContainerSpec]):
        super().__init__(name, containers, is_job=True)


class ResourceNameGenerator:
    """Generates meaningful names for Nautilus resources."""
    
    @staticmethod
    def generate_container_name(algorithm: str, container_index: int, seed: int, container_suffix: str = "") -> str:
        """Generate meaningful container name with seed for W&B run mapping."""
        algo_short = algorithm.lower().replace('_', '-')
        base_name = f"rb-{algo_short}-cntnr-{container_index + 1}-s{seed}"
        if container_suffix:
            base_name = f"{base_name}-{container_suffix}"
        return base_name
    
    @staticmethod
    def generate_resource_name(timestamp: str, branch: str, exp_suffix: str, 
                             algorithms: List[str], resource_index: int = 0, 
                             seed: Optional[int] = None) -> str:
        """Generate meaningful pod/job name."""
        # Clean and format components
        branch_clean = branch.replace('_', '-').lower()
        suffix_clean = exp_suffix.replace('_', '-').lower() if exp_suffix else ""
        
        # Create algorithm component
        if len(algorithms) == 1:
            algo_part = algorithms[0].lower().replace('_', '-')
            if seed:
                algo_part = f"{algo_part}-seed{seed}"
        else:
            algo_part = "multi" 
            other_parts = "-".join(sorted(set(algo.lower().replace('_', '-') for algo in algorithms)))
            if len(other_parts) < 10:
                algo_part = f"{algo_part}-{other_parts}"
            if resource_index > 0:
                algo_part = f"{algo_part}-{resource_index + 1}"
        
        # Combine components
        name_parts = ["rainbow", timestamp, branch_clean]
        if suffix_clean:
            name_parts.append(suffix_clean)
        name_parts.append(algo_part)
        
        return "-".join(name_parts)
    
    @staticmethod
    def generate_run_name(env_id: str, robot: str, algorithm: str, 
                         exp_suffix: str, container_index: int, seed: int) -> str:
        """Generate meaningful W&B run name."""
        env_short = env_id.split('-')[0].lower()
        return f"{env_short}_{robot}_{algorithm}_{exp_suffix}_container{container_index + 1}_seed{seed}"


def generate_experiment_name(env_id: str, robot: str, algo: str, suffix: str = "") -> str:
    """Generate a standard experiment name from environment, robot, algorithm, and optional suffix."""
    env_name = env_id.split('-')[0]
    exp_name = f"{env_name}_{robot}_{algo}"
    if suffix:
        exp_name = f"{exp_name}_{suffix}"
    
    return exp_name


def _parse_sweep_lists(config: NautilusPodConfig) -> tuple:
    """Parse CLI-level sweep lists into (env_ids, robots) lists.
    Returns ([], []) when no sweep is configured."""
    env_ids = [e.strip() for e in config.env_ids.split(',') if e.strip()] if config.env_ids else []
    robots = [r.strip() for r in config.robots_list.split(',') if r.strip()] if config.robots_list else []
    return env_ids, robots


CONTAINER_CONFIG_RESERVED_KEYS = {
    'algo', 'online_learning_timesteps', 'offline_learning_grad_steps',
    'robot', 'env_id', 'container_suffix', 'env_ids', 'robots',
}

RESERVED_KEY_DEFAULTS = {
    'algo': 'SAC',
    'robot': 'xarm6_robotiq',
    'env_id': 'PickCube-v1',
    'online_learning_timesteps': '1_000_000',
    'offline_learning_grad_steps': '100_000',
}


def _resolve(*values):
    """Return the first non-None value. Used for three-tier precedence: explicit CLI > config file > hardcoded default."""
    for v in values:
        if v is not None:
            return v
    return None


def create_container_spec_from_config(config: NautilusPodConfig, container_index: int, 
                                     container_specific_config: Dict[int, Dict[str, Any]], 
                                     exp_name: str, timestamp: str) -> ContainerSpec:
    """Create a ContainerSpec from configuration."""
    seed = random.randint(1, 10000)
    cli_env_ids, cli_robots = _parse_sweep_lists(config)
    
    if container_index in container_specific_config:
        container_config = container_specific_config[container_index]
        # Three-tier precedence: explicit CLI (not None) > config file > hardcoded default
        algorithm = _resolve(config.algo, container_config.get('algo'), RESERVED_KEY_DEFAULTS['algo'])
        online_learning_timesteps = _resolve(config.online_learning_timesteps, container_config.get('online_learning_timesteps'), RESERVED_KEY_DEFAULTS['online_learning_timesteps'])
        offline_learning_grad_steps = _resolve(config.offline_learning_grad_steps, container_config.get('offline_learning_grad_steps'), RESERVED_KEY_DEFAULTS['offline_learning_grad_steps'])
        robot = _resolve(config.robot, container_config.get('robot'), RESERVED_KEY_DEFAULTS['robot'])
        env_id = _resolve(config.env_id, container_config.get('env_id'), RESERVED_KEY_DEFAULTS['env_id'])
        container_suffix = container_config.get('container_suffix', "").replace('_', '-')

        # Sweep lists: explicit CLI takes precedence, then JSON lists
        sweep_env_ids = cli_env_ids if cli_env_ids else container_config.get('env_ids', [])
        sweep_robots = cli_robots if cli_robots else container_config.get('robots', [])
        if isinstance(sweep_env_ids, str):
            sweep_env_ids = [e.strip() for e in sweep_env_ids.split(',') if e.strip()]
        if isinstance(sweep_robots, str):
            sweep_robots = [r.strip() for r in sweep_robots.split(',') if r.strip()]
        
        container_extra = []
        for key, value in container_config.items():
            if key not in CONTAINER_CONFIG_RESERVED_KEYS:
                if isinstance(value, bool):
                    if value:
                        container_extra.append(f"--{key} ")
                    else:
                        container_extra.append(f"--no-{key} ")
                else:
                    container_extra.append(f"--{key} {value}")
        extra_args = ' '.join(container_extra)
        if config.extra:
            extra_args += f" {config.extra}"
        
        container_exp_name = generate_experiment_name(env_id, robot, algorithm, config.exp_suffix)
    else:
        algorithm = _resolve(config.algo, RESERVED_KEY_DEFAULTS['algo'])
        online_learning_timesteps = _resolve(config.online_learning_timesteps, RESERVED_KEY_DEFAULTS['online_learning_timesteps'])
        offline_learning_grad_steps = _resolve(config.offline_learning_grad_steps, RESERVED_KEY_DEFAULTS['offline_learning_grad_steps'])
        robot = _resolve(config.robot, RESERVED_KEY_DEFAULTS['robot'])
        env_id = _resolve(config.env_id, RESERVED_KEY_DEFAULTS['env_id'])
        extra_args = config.extra
        container_exp_name = exp_name
        container_suffix = ""
        sweep_env_ids = cli_env_ids
        sweep_robots = cli_robots
    
    container_name = ResourceNameGenerator.generate_container_name(algorithm, container_index, seed, container_suffix)
    run_name = ResourceNameGenerator.generate_run_name(
        env_id, robot, algorithm, config.exp_suffix, container_index, seed
    )
    
    return ContainerSpec(
        name=container_name,
        algorithm=algorithm,
        robot=robot,
        env_id=env_id,
        seed=seed,
        online_learning_timesteps=online_learning_timesteps,
        offline_learning_grad_steps=offline_learning_grad_steps,
        exp_name=container_exp_name,
        run_name=run_name,
        branch=config.branch,
        wandb_entity=config.wandb_entity,
        wandb_project=config.wandb_project,
        extra_args=extra_args,
        save_models=config.save_models,
        container_suffix=container_suffix,
        script_cmd=config.script_cmd,
        exp_suffix=config.exp_suffix,
        env_ids=sweep_env_ids,
        robots=sweep_robots,
    )


def split_container_configs(container_configs: dict, nsplit: int) -> List[dict]:
    """
    Split container configurations across multiple jobs/pods.
    
    Args:
        container_configs: Dict mapping container index to configuration
        nsplit: Number of jobs/pods to split across
    
    Returns:
        List[dict]: List of dicts, each containing configs for one job/pod
    """
    if nsplit <= 1:
        return [container_configs]
    
    # Get all container indices and sort them
    container_indices = sorted(container_configs.keys())
    total_containers = len(container_indices)
    
    # Calculate containers per split
    containers_per_split = total_containers // nsplit
    remainder = total_containers % nsplit
    
    splits = []
    start_idx = 0
    
    for i in range(nsplit):
        # Add one extra container to first 'remainder' splits
        current_split_size = containers_per_split + (1 if i < remainder else 0)
        end_idx = start_idx + current_split_size
        
        # Create config dict for this split, remapping indices to start from 0
        split_config = {}
        for j, original_idx in enumerate(container_indices[start_idx:end_idx]):
            split_config[j] = container_configs[original_idx]
        
        splits.append(split_config)
        start_idx = end_idx
    
    return splits


def parse_container_config_file(container_config_file: str, num_containers: int, nsplit: int = 1) -> dict:
    """
    Parse container-specific configuration from JSON file.
    
    The JSON file should contain container configurations keyed by container index (0-based).
    Each container config can include:
    - algo: Algorithm to use (SAC, TD3, CQL, CALQL)
    - robot: Robot type (e.g., xarm6_robotiq, panda)
    - env_id: Environment ID (e.g., PickCube-v1)
    - online_learning_timesteps: Total online learning timesteps
    - offline_learning_grad_steps: Total offline learning gradient steps
    - container_suffix: Optional suffix for container and wandb group naming
    - Any other training parameters as extra arguments
    
    Args:
        container_config_file: Path to JSON configuration file
        num_containers: Number of containers (used for validation when nsplit=1)
        nsplit: Number of jobs/pods to split configurations across
    
    Example:
    {
      "0": {
        "algo": "SAC",
        "container_suffix": "baseline",
        "online_learning_timesteps": "1_000_000"
      },
      "1": {
        "algo": "TD3", 
        "container_suffix": "experiment1",
        "online_learning_timesteps": "1_000_000"
      }
    }
    
    Returns:
        dict: When nsplit=1, returns dict mapping container index to configuration.
              When nsplit>1, returns dict with 'splits' key containing list of split configs.
    """
    if not container_config_file:
        return {}
    
    try:
        with open(container_config_file, 'r') as f:
            config_dict = json.load(f)
        
        # Convert string keys to integers and validate
        container_specific_config = {}
        for key_str, config in config_dict.items():
            try:
                container_idx = int(key_str)
                container_specific_config[container_idx] = config
            except ValueError:
                print(f"Warning: Invalid container index '{key_str}', must be an integer.")
        
        # If nsplit > 1, split the configurations and return in a different format
        if nsplit > 1:
            if not container_specific_config:
                print("Warning: No valid container configurations found for splitting.")
                return {'splits': []}
            
            print(f"Splitting {len(container_specific_config)} containers across {nsplit} jobs/pods")
            splits = split_container_configs(container_specific_config, nsplit)
            return {'splits': splits}
        else:
            # Legacy behavior: validate against num_containers
            filtered_config = {}
            for container_idx, config in container_specific_config.items():
                if 0 <= container_idx < num_containers:
                    filtered_config[container_idx] = config
                else:
                    print(f"Warning: Container index {container_idx} out of range (0-{num_containers-1}), ignoring.")
            
            return filtered_config
            
    except FileNotFoundError:
        print(f"Error: Container config file '{container_config_file}' not found.")
        exit(1)
    except json.JSONDecodeError as e:
        print(f"Error parsing container config JSON file: {e}")
        exit(1)


###############################################################################
# Queue management helpers
###############################################################################

def get_active_pod_count() -> int:
    """Count all non-terminal pods (Pending/Running) in the current namespace."""
    try:
        result = subprocess.run(
            ['kubectl', 'get', 'pods', '-o', 'json'],
            capture_output=True, text=True, check=True,
        )
        pods = json.loads(result.stdout)
        active = 0
        for pod in pods.get('items', []):
            phase = pod.get('status', {}).get('phase', '')
            if phase in ('Pending', 'Running', 'Unknown'):
                active += 1
        return active
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"Warning: failed to query namespace pods: {e}")
        return 0


@dataclass
class OurJobStatuses:
    active_names: List[str]
    completed_names: List[str]
    suspended_names: List[str]


def get_our_job_statuses(queue_group_id: str) -> OurJobStatuses:
    """Query our jobs by the rainbow-queue-group label and classify them."""
    try:
        result = subprocess.run(
            ['kubectl', 'get', 'jobs',
             '-l', f'rainbow-queue-group={queue_group_id}',
             '-o', 'json'],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        print(f"Warning: failed to query our jobs: {e}")
        return OurJobStatuses([], [], [])

    active, completed, suspended = [], [], []
    for job in data.get('items', []):
        name = job['metadata']['name']
        spec_suspended = job.get('spec', {}).get('suspend', False)

        conditions = job.get('status', {}).get('conditions', [])
        is_done = any(
            c.get('type') in ('Complete', 'Failed') and c.get('status') == 'True'
            for c in conditions
        )

        if is_done:
            completed.append(name)
        elif spec_suspended:
            suspended.append(name)
        else:
            active.append(name)

    return OurJobStatuses(active, completed, suspended)


def compute_available_slots(namespace_pod_limit: int, max_concurrent: int,
                            active_pod_count: int, our_active_count: int) -> int:
    """Return how many of our suspended jobs we can unsuspend right now."""
    namespace_slots = namespace_pod_limit - active_pod_count
    if max_concurrent > 0:
        our_slots = max_concurrent - our_active_count
        return max(0, min(namespace_slots, our_slots))
    return max(0, namespace_slots)


def unsuspend_jobs(job_names: List[str]) -> int:
    """Patch a list of jobs to set suspend=false. Returns count of successes."""
    ok = 0
    for name in job_names:
        try:
            subprocess.run(
                ['kubectl', 'patch', 'job', name, '-p', '{"spec":{"suspend":false}}'],
                capture_output=True, text=True, check=True,
            )
            print(f"  ▸ Unsuspended job: {name}")
            ok += 1
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Failed to unsuspend {name}: {e}")
    return ok


def monitor_and_unsuspend(queue_group_id: str, namespace_pod_limit: int,
                          max_concurrent: int, poll_interval: int = 30) -> None:
    """Poll loop that unsuspends our jobs as namespace capacity frees up.

    Runs until all our jobs are either completed or failed. Handles SIGINT
    gracefully by printing a final status and exiting.
    """
    stop_event = threading.Event()

    def _handle_sigint(sig, frame):
        stop_event.set()

    prev_handler = signal.signal(signal.SIGINT, _handle_sigint)

    try:
        while not stop_event.is_set():
            statuses = get_our_job_statuses(queue_group_id)
            active_pods = get_active_pod_count()

            total_ours = (len(statuses.active_names)
                          + len(statuses.completed_names)
                          + len(statuses.suspended_names))

            print(f"\n[Queue] Namespace pods: {active_pods}/{namespace_pod_limit} | "
                  f"Ours: {len(statuses.active_names)} running, "
                  f"{len(statuses.completed_names)} done, "
                  f"{len(statuses.suspended_names)} queued  "
                  f"({len(statuses.completed_names)}/{total_ours} total complete)")

            if not statuses.suspended_names and not statuses.active_names:
                print("[Queue] All jobs finished.")
                break

            if stop_event.is_set():
                print(f"\n[Queue] Interrupted. {len(statuses.suspended_names)} jobs remain suspended. "
                      f"Re-attach with:\n  python nautilus_configs/queue_watcher.py "
                      f"--label {queue_group_id} -nl {namespace_pod_limit}")
                break

            if statuses.suspended_names:
                slots = compute_available_slots(
                    namespace_pod_limit, max_concurrent,
                    active_pods, len(statuses.active_names),
                )
                if slots > 0:
                    to_unsuspend = statuses.suspended_names[:slots]
                    print(f"  Unsuspending {len(to_unsuspend)} job(s)...")
                    unsuspend_jobs(to_unsuspend)
                else:
                    print(f"  No slots available, waiting {poll_interval}s...")
            else:
                print(f"  All submitted, waiting for {len(statuses.active_names)} active job(s) to finish...")

            stop_event.wait(timeout=poll_interval)
    finally:
        signal.signal(signal.SIGINT, prev_handler)


def main() -> None:
    # Extract --extra value from sys.argv BEFORE tyro processes it to prevent normalization
    extra_value_raw = ""
    if '--extra' in sys.argv:
        extra_idx = sys.argv.index('--extra')
        if extra_idx + 1 < len(sys.argv):
            extra_value_raw = sys.argv[extra_idx + 1]
    
    config = tyro.cli(NautilusPodConfig)
    
    # Restore the original extra value if we captured it
    if extra_value_raw:
        config.extra = extra_value_raw

    # Resolve None sentinel values to defaults for display and top-level logic.
    # config.* fields stay as-is (possibly None) so create_container_spec_from_config
    # can distinguish "explicitly set on CLI" from "not provided".
    resolved_algo = _resolve(config.algo, RESERVED_KEY_DEFAULTS['algo'])
    resolved_robot = _resolve(config.robot, RESERVED_KEY_DEFAULTS['robot'])
    resolved_env_id = _resolve(config.env_id, RESERVED_KEY_DEFAULTS['env_id'])

    exp_name = generate_experiment_name(resolved_env_id, resolved_robot, resolved_algo, config.exp_suffix)
    timestamp = datetime.now().strftime("%m%d-%H%M")
    queue_group_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    queuing_enabled = config.jobs and config.namespace_pod_limit > 0

    nautilus_type = "job" if config.jobs and config.algo != "DUMMY" else "pod"
    if config.yaml_file is None:
        yaml_file = f"nautilus_configs/db-rainbow-{nautilus_type}.yaml"
    else:
        yaml_file = config.yaml_file

    # Parse container-specific configuration
    container_specific_config = parse_container_config_file(config.container_config_file, config.num_containers, config.nsplit)
    
    # Validation for nsplit
    if config.nsplit > 1:
        if not config.container_config_file:
            print("Error: nsplit > 1 requires a container_config_file to be specified.")
            exit(1)
        
        if 'splits' not in container_specific_config:
            print("Error: Failed to parse container configurations for splitting.")
            exit(1)
            
        total_config_containers = sum(len(split_config) for split_config in container_specific_config['splits'])
        if total_config_containers == 0:
            print("Error: No valid container configurations found in the config file.")
            exit(1)
            
        if config.nsplit > total_config_containers:
            print(f"Warning: nsplit ({config.nsplit}) is greater than the number of containers in config file ({total_config_containers}). "
                  f"Reducing nsplit to {total_config_containers}.")
            config.nsplit = total_config_containers
            # Re-parse with corrected nsplit
            container_specific_config = parse_container_config_file(config.container_config_file, config.num_containers, config.nsplit)
    
    # Determine actual number of pods to launch based on nsplit and repeat
    if config.nsplit > 1 and config.container_config_file:
        actual_num_pods = config.nsplit * config.repeat
        total_containers_from_config = sum(len(split_config) for split_config in container_specific_config['splits'])
        print(f"Launching {actual_num_pods} {nautilus_type}(s) total ({config.nsplit} splits × {config.repeat} repeats):")
        print(f"  Total containers from config: {total_containers_from_config}")
        print(f"  Split across {config.nsplit} {nautilus_type}(s), repeated {config.repeat} time(s)")
    else:
        actual_num_pods = config.repeat
        print(f"Launching total {actual_num_pods} {nautilus_type}(s) (repeated {config.repeat} time(s)):")
        print(f"  Each {nautilus_type} has {config.num_containers} container(s)")
    print(f"  Git branch: {config.branch}")
    print(f"  YAML template: {yaml_file}")
    print(f"  Base configuration: {resolved_algo}, {resolved_robot}, {resolved_env_id}")
    if config.extra:
        print(f"  Global extra args: {config.extra}")
    if container_specific_config:
        print(f"  Container-specific configs: {len(container_specific_config)} containers customized")
    print()

    if config.script_cmd is not None:
        config.algo = "SCRIPT"
        config.repeat = 1
        config.num_containers = 1

    # Handle dummy algorithm special case
    if config.algo == "DUMMY":
        # Create a simple dummy container spec
        dummy_container = ContainerSpec(
            name="dummy-container",
            algorithm="DUMMY",
            robot="",
            env_id="",
            seed=1,
            online_learning_timesteps="",
            offline_learning_grad_steps="",
            exp_name="",
            run_name="",
            branch=config.branch,
            wandb_entity="",
            wandb_project="",
            extra_args="",
            save_models=False,
            container_suffix="",
            script_cmd=None
        )
        
        # Generate resource name
        dummy_name = ResourceNameGenerator.generate_resource_name(
            timestamp, config.branch, "", ["DUMMY"]
        )
        
        # Create and launch dummy pod using the same infrastructure
        resource = NautilusPod(dummy_name, [dummy_container])
        
        print(f"Launching dummy pod: {dummy_name}")
        print(f"  • {dummy_container.name}: {dummy_container.algorithm}")
        
        success = resource.launch(yaml_file)
        if success:
            print(f"  ✓ Successfully launched dummy pod: {dummy_name}")
        else:
            print(f"  ✗ Failed to launch dummy pod: {dummy_name}")
        print(f"Remember to delete it once done.")
        return
    else:
        print(f"  Wandb entity: {config.wandb_entity}")
        print(f"  Wandb project: {config.wandb_project}")
        print(f"  Base wandb group: {exp_name}")
        print()

    # Compute initial available slots for queue management
    initial_slots = actual_num_pods  # no limit by default
    if queuing_enabled:
        active_pods = get_active_pod_count()
        initial_slots = compute_available_slots(
            config.namespace_pod_limit, config.max_concurrent,
            active_pods, 0,
        )
        print(f"[Queue] Namespace pods: {active_pods}/{config.namespace_pod_limit} | "
              f"Available slots: {initial_slots}")
        if initial_slots < actual_num_pods:
            print(f"[Queue] Will submit {min(initial_slots, actual_num_pods)} active + "
                  f"{max(0, actual_num_pods - initial_slots)} suspended")
        else:
            print(f"[Queue] Enough room for all {actual_num_pods} jobs")
        print(f"[Queue] Group ID: {queue_group_id}")
        print()

    launched_active = 0
    launched_suspended = 0

    # Launch resources
    for i in range(actual_num_pods):
        # Create container specifications
        containers: List[ContainerSpec] = []
        algorithms_used: List[str] = []
        
        # Handle split configuration vs regular configuration
        if config.nsplit > 1 and config.container_config_file:
            # Calculate which split and which repeat this is
            split_idx = i % config.nsplit
            repeat_idx = i // config.nsplit
            
            # Use the specific split configuration for this pod
            current_split_config = container_specific_config['splits'][split_idx]
            num_containers_in_split = len(current_split_config)
            
            for j in range(num_containers_in_split):
                container_spec = create_container_spec_from_config(
                    config, j, current_split_config, exp_name, timestamp
                )
                containers.append(container_spec)
                algorithms_used.append(container_spec.algorithm)
        else:
            # Regular behavior: use num_containers (repeat_idx = i in this case)
            repeat_idx = i
            
            for j in range(config.num_containers):
                container_spec = create_container_spec_from_config(
                    config, j, container_specific_config, exp_name, timestamp
                )
                containers.append(container_spec)
                algorithms_used.append(container_spec.algorithm)
        
        # Generate resource name
        seed_for_name = containers[0].seed if len(containers) == 1 else None
        
        # Add split and repeat suffixes to experiment name
        exp_suffix_with_modifiers = config.exp_suffix
        
        if config.nsplit > 1 and config.container_config_file:
            # For split configurations, use short format: s1-3 means split 1 of 3
            split_suffix = f"s{split_idx+1}-{config.nsplit}"
            if config.repeat > 1:
                split_suffix = f"{split_suffix}-r{repeat_idx+1}-{config.repeat}"
                
            if exp_suffix_with_modifiers:
                exp_suffix_with_modifiers = f"{exp_suffix_with_modifiers}-{split_suffix}"
            else:
                exp_suffix_with_modifiers = split_suffix
        elif config.repeat > 1:
            # For regular configurations with repeat > 1, use short format: r1-3 means repeat 1 of 3
            repeat_suffix = f"r{repeat_idx+1}-{config.repeat}"
            if exp_suffix_with_modifiers:
                exp_suffix_with_modifiers = f"{exp_suffix_with_modifiers}-{repeat_suffix}"
            else:
                exp_suffix_with_modifiers = repeat_suffix
        
        resource_name = ResourceNameGenerator.generate_resource_name(
            timestamp, config.branch, exp_suffix_with_modifiers, algorithms_used, i, seed_for_name
        )
        
        # Create and launch the appropriate resource
        if config.jobs:
            resource = NautilusJob(resource_name, containers)
        else:
            resource = NautilusPod(resource_name, containers)
        
        if config.nsplit > 1 and config.container_config_file:
            print(f"Launching {nautilus_type} {i+1}/{actual_num_pods} (split {split_idx+1}/{config.nsplit}, repeat {repeat_idx+1}/{config.repeat}): {resource_name}")
            print(f"  Containers in this split: {len(containers)}")
        else:
            if config.repeat > 1:
                print(f"Launching {nautilus_type} {i+1}/{actual_num_pods} (repeat {repeat_idx+1}/{config.repeat}): {resource_name}")
            else:
                print(f"Launching {nautilus_type} {i+1}/{actual_num_pods}: {resource_name}")
        
        for container in containers:
            wandb_group = container.exp_name
            if container.container_suffix:
                wandb_group = f"{container.exp_name}_{container.container_suffix}"
            
            extra_info = []
            if container.extra_args.strip():
                extra_info.append(f"extras: {container.extra_args.strip()}")
            
            combos = container.get_env_robot_combinations()
            if len(combos) > 1:
                n_envs = len(container.env_ids) if container.env_ids else 1
                n_robots = len(container.robots) if container.robots else 1
                print(f"  • {container.name}: {container.algorithm}, sweep {n_envs} env(s) x {n_robots} robot(s) = {len(combos)} sequential runs")
                for combo_env, combo_robot in combos:
                    combo_group = generate_experiment_name(combo_env, combo_robot, container.algorithm, container.exp_suffix)
                    if container.container_suffix:
                        combo_group = f"{combo_group}_{container.container_suffix}"
                    print(f"      {combo_env} x {combo_robot}  (wandb_group: {combo_group})")
            else:
                print(f"  • {container.name}: {container.algorithm}, {container.robot}, {container.env_id}")
                print(f"    wandb_group: {wandb_group}")
            if extra_info:
                print(f"    {', '.join(extra_info)}")
        
        should_suspend = queuing_enabled and (launched_active >= initial_slots)
        success = resource.launch(
            yaml_file,
            suspend=should_suspend,
            queue_group_label=queue_group_id if queuing_enabled else None,
        )
        if success:
            if should_suspend:
                launched_suspended += 1
                print(f"  ⏸ Submitted suspended: {resource_name}")
            else:
                launched_active += 1
                print(f"  ✓ Successfully launched {resource_name}")
        else:
            print(f"  ✗ Failed to launch {resource_name}")
        print()

    # Enter queue monitoring loop if any jobs were suspended
    if queuing_enabled and launched_suspended > 0:
        print(f"\n{'='*60}")
        print(f"[Queue] Submitted {launched_active} active + {launched_suspended} suspended jobs")
        print(f"[Queue] Entering monitoring loop (poll every 30s, Ctrl+C to detach)...")
        print(f"{'='*60}")
        monitor_and_unsuspend(
            queue_group_id, config.namespace_pod_limit, config.max_concurrent,
        )
    elif queuing_enabled:
        print(f"\n[Queue] All {launched_active} jobs fit within namespace limit, no queuing needed.")

if __name__ == "__main__":
    main()