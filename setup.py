"""Setup script for AI Content Authenticity Detector."""

from setuptools import setup, find_packages
import os

# Read README for long description
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ai-content-authenticity-detector",
    version="1.0.0",
    author="Chintan Parekh",
    author_email="chintan@example.com",
    description="Advanced AI-powered tool for detecting AI-generated content across multiple modalities",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ai-content-authenticity-detector",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security",
        "Topic :: Text Processing :: Linguistic",
        "Topic :: Multimedia :: Graphics",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
    ],
    python_requires=">=3.11",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-asyncio>=0.21.1",
            "pytest-mock>=3.12.0",
            "black>=23.11.0",
            "flake8>=6.1.0",
            "mypy>=1.7.1",
        ],
        "gpu": [
            "torch[cuda]>=2.1.1",
            "torchvision[cuda]>=0.16.1",
            "torchaudio[cuda]>=2.1.1",
        ],
        "full": [
            "selenium>=4.15.2",
            "webdriver-manager>=4.0.1",
            "psutil>=5.9.6",
            "memory-profiler>=0.61.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "authenticity-detector=src.cli:main",
            "detector-api=api_server:main",
            "detector-web=app:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json", "*.md", "*.txt"],
        "browser-extension": ["*"],
    },
    zip_safe=False,
    keywords=[
        "ai-detection", "deepfake", "text-analysis", "image-analysis", 
        "audio-analysis", "content-verification", "authenticity", 
        "machine-learning", "nlp", "computer-vision"
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/ai-content-authenticity-detector/issues",
        "Source": "https://github.com/yourusername/ai-content-authenticity-detector",
        "Documentation": "https://github.com/yourusername/ai-content-authenticity-detector/blob/main/README.md",
    },
)
