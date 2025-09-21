"""Configuration management for AI Content Authenticity Detector."""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path


class Config:
    """Configuration manager for the authenticity detector."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration."""
        self.config_path = config_path or "config.yaml"
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from file or environment variables."""
        config = {}
        
        # Try to load from YAML file
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    config = yaml.safe_load(f) or {}
            except Exception as e:
                print(f"Warning: Could not load config file {self.config_path}: {e}")
        
        # Override with environment variables
        config.update({
            'openai_api_key': os.getenv('OPENAI_API_KEY'),
            'openai_model': os.getenv('OPENAI_MODEL', 'gpt-4'),
            'text_threshold': float(os.getenv('TEXT_AUTHENTICITY_THRESHOLD', '0.7')),
            'image_threshold': float(os.getenv('IMAGE_AUTHENTICITY_THRESHOLD', '0.8')),
            'audio_threshold': float(os.getenv('AUDIO_AUTHENTICITY_THRESHOLD', '0.75')),
            'ensemble_weight': float(os.getenv('ENSEMBLE_WEIGHT', '0.6')),
            'models_dir': os.getenv('MODELS_DIR', './models'),
            'cache_dir': os.getenv('CACHE_DIR', './cache'),
            'log_level': os.getenv('LOG_LEVEL', 'INFO'),
            'max_file_size_mb': int(os.getenv('MAX_FILE_SIZE_MB', '50')),
            'max_batch_size': int(os.getenv('MAX_BATCH_SIZE', '10')),
            'processing_timeout': int(os.getenv('PROCESSING_TIMEOUT', '300'))
        })
        
        return config
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self.config.get(key, default)
    
    def __getitem__(self, key: str) -> Any:
        """Get configuration value using bracket notation."""
        return self.config[key]
    
    def __contains__(self, key: str) -> bool:
        """Check if configuration key exists."""
        return key in self.config
