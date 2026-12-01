"""Common configuration primitives shared by training and inference."""

from opendde.config.common.parser import parse_configs, parse_sys_args, save_config

__all__ = ["parse_configs", "parse_sys_args", "save_config"]
