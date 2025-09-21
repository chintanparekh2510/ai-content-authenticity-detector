"""AI Content Authenticity Detector - Advanced multi-modal AI content detection."""

__version__ = "1.0.0"
__author__ = "Chintan Parekh"
__email__ = "chintan@example.com"

from .authenticity_detector import AuthenticityDetector
from .text_detector import TextAuthenticityDetector
from .image_detector import ImageAuthenticityDetector
from .audio_detector import AudioAuthenticityDetector

__all__ = [
    "AuthenticityDetector",
    "TextAuthenticityDetector", 
    "ImageAuthenticityDetector",
    "AudioAuthenticityDetector"
]
