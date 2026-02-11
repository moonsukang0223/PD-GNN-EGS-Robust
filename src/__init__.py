"""
PD-GNN-EGS-Robust: A framework for mapping survival bypasses in Parkinson's Disease.
Root package for the EGS-GNN Discovery Engine.
"""

from .pipeline import EGSDiscoveryPipeline
from .model import EGSGNN
from .data_loader import PDDataLoader

__version__ = "1.0.0"
__author__ = "Joonsung Kang"