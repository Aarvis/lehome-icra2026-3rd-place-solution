"""
LeHome Challenge Policy Module

This module provides the base policy interface and implementations
for the LeHome Challenge evaluation framework.
"""

from .base_policy import BasePolicy
from .registry import PolicyRegistry

# Import policy implementations (this will auto-register them)
from .example_participant_policy import CustomPolicy
from .openpi_policy import OpenPIPolicy
from .openpi_ws_policy import OpenPIWebsocketPolicy

try:
    from .lerobot_policy import LeRobotPolicy
except Exception:
    # Make lerobot optional for non-lerobot policy types (e.g., custom/openpi).
    LeRobotPolicy = None
from .docker_policy import DockerPolicy

__all__ = [
    "BasePolicy",
    "PolicyRegistry",
    "LeRobotPolicy", 
    "CustomPolicy", 
    "OpenPIPolicy",
    "OpenPIWebsocketPolicy",
    "DockerPolicy",
]
