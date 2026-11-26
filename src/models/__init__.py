"""Causal language model wrappers for Base NTP, Standard MTP, and Improved MTP."""

from .base_ntp import BaseNTPModel, LMOutput
from .losses import compute_shifted_masked_ce
from .mtp_blocks import MTPResidualBlock
from .standard_mtp import StandardMTPModel

__all__ = [
    "BaseNTPModel",
    "LMOutput",
    "MTPResidualBlock",
    "StandardMTPModel",
    "compute_shifted_masked_ce",
]
