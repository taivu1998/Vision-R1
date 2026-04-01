import argparse
from copy import deepcopy
from typing import Any, Dict

import yaml


class ConfigParser:
    """
    Parses configuration from YAML files and allows command-line overrides.
    Priority: CLI Args > YAML Config.
    """

    @staticmethod
    def load_yaml(path: str) -> Dict[str, Any]:
        """Load a YAML configuration file."""
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if not isinstance(config, dict):
            raise ValueError(f"Configuration file must contain a mapping: {path}")
        return config

    @staticmethod
    def parse_args(default_config_path: str = "configs/grpo_config.yaml") -> Dict[str, Any]:
        """
        Parse CLI arguments and merge them with the YAML config.
        Example: python script.py --training.learning_rate 1e-5
        """
        parser = argparse.ArgumentParser(description="Vision-R1 Training")
        parser.add_argument(
            "--config",
            type=str,
            default=default_config_path,
            help="Path to YAML config",
        )

        args, remaining_argv = parser.parse_known_args()
        config = ConfigParser.load_yaml(args.config)

        flat_config = ConfigParser.flatten_dict(config)
        overrides = ConfigParser.parse_overrides(remaining_argv, flat_config, parser)

        merged_config = deepcopy(config)
        for key, value in overrides.items():
            keys = key.split(".")
            target = merged_config
            for part in keys[:-1]:
                target = target.setdefault(part, {})
            target[keys[-1]] = value

        return merged_config

    @staticmethod
    def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
        items = []
        for key, value in d.items():
            new_key = parent_key + sep + key if parent_key else key
            if isinstance(value, dict):
                items.extend(ConfigParser.flatten_dict(value, new_key, sep=sep).items())
            else:
                items.append((new_key, value))
        return dict(items)

    @staticmethod
    def parse_overrides(argv, flat_config: Dict[str, Any], parser: argparse.ArgumentParser) -> Dict[str, Any]:
        overrides: Dict[str, Any] = {}
        i = 0
        while i < len(argv):
            token = argv[i]
            if not token.startswith("--"):
                parser.error(f"Unexpected argument {token!r}. Overrides must start with '--'.")

            body = token[2:]
            consumed = 1
            if "=" in body:
                key, raw_value = body.split("=", 1)
            else:
                key = body
                if key not in flat_config:
                    parser.error(f"Unknown configuration override: --{key}")

                default_value = flat_config[key]
                if isinstance(default_value, bool):
                    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                        raw_value = argv[i + 1]
                        consumed = 2
                    else:
                        raw_value = "true"
                else:
                    if i + 1 >= len(argv):
                        parser.error(f"Missing value for configuration override --{key}")
                    raw_value = argv[i + 1]
                    consumed = 2

            if key not in flat_config:
                parser.error(f"Unknown configuration override: --{key}")

            overrides[key] = ConfigParser.coerce_value(
                raw_value,
                flat_config[key],
                key=key,
                parser=parser,
            )
            i += consumed

        return overrides

    @staticmethod
    def coerce_value(
        raw_value: str,
        default_value: Any,
        *,
        key: str,
        parser: argparse.ArgumentParser,
    ) -> Any:
        if isinstance(default_value, bool):
            normalized = raw_value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            parser.error(
                f"Invalid boolean override for --{key}: {raw_value!r}. "
                "Use true/false, yes/no, on/off, or 1/0."
            )

        if isinstance(default_value, int) and not isinstance(default_value, bool):
            try:
                return int(raw_value)
            except ValueError:
                parser.error(f"Invalid integer override for --{key}: {raw_value!r}")

        if isinstance(default_value, float):
            try:
                return float(raw_value)
            except ValueError:
                parser.error(f"Invalid float override for --{key}: {raw_value!r}")

        if isinstance(default_value, list):
            parsed_value = yaml.safe_load(raw_value)
            if not isinstance(parsed_value, list):
                parser.error(f"Invalid list override for --{key}: {raw_value!r}")
            return parsed_value

        if isinstance(default_value, dict):
            parsed_value = yaml.safe_load(raw_value)
            if not isinstance(parsed_value, dict):
                parser.error(f"Invalid mapping override for --{key}: {raw_value!r}")
            return parsed_value

        if default_value is None:
            return yaml.safe_load(raw_value)

        return raw_value

    @staticmethod
    def save_yaml(config: Dict[str, Any], path: str):
        """Save the configuration dictionary to YAML."""
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)
