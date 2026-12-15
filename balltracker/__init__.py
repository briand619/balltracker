"""balltracker: detect balls pocketed in a game of 9-ball from video."""
from .geometry import TableGeometry
from .pipeline import AnalysisResult, analyze_video

__all__ = ["TableGeometry", "AnalysisResult", "analyze_video"]
__version__ = "0.1.0"
