import yaml
import argparse
from typing import Dict, Any

class ConfigParser:
    """
    Parses configuration from YAML files and allows command-line overrides.
    Priority: CLI Args > YAML Config.
    """
    
    @staticmethod
    def load_yaml(path: str) -> Dict[str, Any]:
        """Loads a YAML configuration file."""
        with open(path, 'r') as f:
            return yaml.safe_load(f)

    @staticmethod
    def parse_args(default_config_path: str = "configs/grpo_config.yaml") -> Dict[str, Any]:
        """
        Parses CLI arguments and merges them with the YAML config.
        Example: python script.py --training.learning_rate 1e-5
        """
        parser = argparse.ArgumentParser(description="Vision-R1 Training")
        parser.add_argument("--config", type=str, default=default_config_path, help="Path to YAML config")
        
        # Parse known args to get config path first
        args, remaining_argv = parser.parse_known_args()
        config = ConfigParser.load_yaml(args.config)
        
        # Dynamic argument parser for overrides
        override_parser = argparse.ArgumentParser()
        
        def flatten_dict(d, parent_key='', sep='.'):
            items = []
            for k, v in d.items():
                new_key = parent_key + sep + k if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                else:
                    items.append((new_key, v))
            return dict(items)

        flat_config = flatten_dict(config)
        for key, value in flat_config.items():
            arg_type = type(value) if value is not None else str
            override_parser.add_argument(f"--{key}", type=arg_type, default=value)

        overrides = override_parser.parse_args(remaining_argv)
        
        # Update config with overrides
        for key, value in vars(overrides).items():
            keys = key.split('.')
            d = config
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value
            
        return config
    
    @staticmethod
    def save_yaml(config: Dict[str, Any], path: str):
        """Saves the configuration dict to a YAML file."""
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)