# Quick Start Guide - AI Content Authenticity Detector 🚀

Get up and running with the AI Content Authenticity Detector in under 5 minutes!

## 📋 Prerequisites

- Python 3.11 or higher
- OpenAI API key (with GPT-4/GPT-5 access)
- CUDA-compatible GPU (recommended for image/video processing)

## 🛠️ Installation

### 1. Clone and Setup

```bash
git clone https://github.com/yourusername/ai-content-authenticity-detector.git
cd ai-content-authenticity-detector
```

### 2. Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# For audio processing (optional but recommended)
# Windows: Download and install from https://github.com/UB-Mannheim/tesseract/wiki
# macOS: brew install tesseract
# Linux: sudo apt-get install tesseract-ocr
```

### 3. Configure Environment

```bash
# Copy environment template
cp env.example .env

# Edit .env with your API keys
# Required: OPENAI_API_KEY=your_openai_api_key_here
```

## 🎯 Quick Demo

### Option 1: Web Interface (Recommended)

```bash
# Start the web application
streamlit run app.py
```

Open your browser to `http://localhost:8501` and start analyzing content!

### Option 2: API Server

```bash
# Start the API server
python api_server.py
```

API will be available at `http://localhost:8000/docs` for interactive documentation.

### Option 3: Command Line

```bash
# Analyze text directly
python -c "
import asyncio
from src.authenticity_detector import AuthenticityDetector

async def demo():
    detector = AuthenticityDetector()
    result = await detector.analyze_content(
        'This is a sample text to analyze for AI generation.',
        'text'
    )
    print(f'Authenticity Score: {result.authenticity_score:.2%}')
    print(f'Risk Level: {result.risk_level}')

asyncio.run(demo())
"
```

## 🔍 Basic Usage Examples

### Analyze Text

```python
from src.authenticity_detector import AuthenticityDetector
import asyncio

async def analyze_text():
    detector = AuthenticityDetector()
    
    text = """
    Artificial intelligence has revolutionized numerous industries and continues 
    to transform the way we approach complex problems. The implementation of 
    machine learning algorithms has enabled organizations to process vast 
    amounts of data efficiently.
    """
    
    result = await detector.analyze_content(text, "text")
    
    print(f"Authenticity Score: {result.authenticity_score:.2%}")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Risk Level: {result.risk_level}")
    print(f"Is Authentic: {result.is_authentic}")

# Run the analysis
asyncio.run(analyze_text())
```

### Analyze Image

```python
async def analyze_image():
    detector = AuthenticityDetector()
    
    result = await detector.analyze_content("path/to/image.jpg", "image")
    
    print(f"Image Authenticity: {result.authenticity_score:.2%}")
    print(f"Detection Models Used: {list(result.model_results.keys())}")

asyncio.run(analyze_image())
```

### Batch Analysis

```python
async def batch_analysis():
    detector = AuthenticityDetector()
    
    items = [
        {"content": "Sample text 1", "type": "text"},
        {"content": "Sample text 2", "type": "text"},
        {"content": "path/to/image.jpg", "type": "image"}
    ]
    
    results = await detector.batch_analyze(items)
    
    for i, result in enumerate(results):
        print(f"Item {i+1}: {result.authenticity_score:.2%} authentic")

asyncio.run(batch_analysis())
```

## 🌐 Web Interface Features

### Text Analysis Tab
- **Direct Input**: Paste text directly for analysis
- **File Upload**: Upload .txt, .md, .doc, .docx files
- **Example Texts**: Try pre-loaded examples
- **Real-time Results**: Get instant authenticity scores

### Image Analysis Tab
- **Upload Images**: Support for JPG, PNG, BMP, TIFF
- **Deepfake Detection**: Advanced AI-generated image detection
- **Metadata Analysis**: Examine file metadata for generation clues
- **Visual Results**: See detection confidence and reasoning

### Audio Analysis Tab
- **Audio Upload**: Support for WAV, MP3, FLAC, M4A
- **Voice Cloning Detection**: Identify AI-generated speech
- **Spectral Analysis**: Frequency domain analysis for artifacts
- **Prosodic Features**: Natural speech pattern analysis

### Batch Analysis Tab
- **Multi-file Upload**: Analyze multiple files simultaneously
- **Mixed Content Types**: Text, images, and audio together
- **Export Results**: Download analysis results in JSON/CSV
- **Progress Tracking**: Real-time analysis progress

## 🔧 API Usage

### Start API Server

```bash
python api_server.py
```

### Text Analysis Endpoint

```bash
curl -X POST "http://localhost:8000/api/v1/analyze/text" \
     -H "Content-Type: application/json" \
     -d '{
       "content": "Text to analyze",
       "detailed": true,
       "use_ensemble": true
     }'
```

### Image Analysis Endpoint

```bash
# Convert image to base64 first
base64_image=$(base64 -w 0 image.jpg)

curl -X POST "http://localhost:8000/api/v1/analyze/image" \
     -H "Content-Type: application/json" \
     -d '{
       "image_data": "'$base64_image'",
       "format": "jpg",
       "detailed": true
     }'
```

### File Upload Endpoint

```bash
curl -X POST "http://localhost:8000/api/v1/analyze/upload" \
     -F "file=@document.txt" \
     -F "detailed=true" \
     -F "use_ensemble=true"
```

## 🔌 Browser Extension

### Installation

1. **Chrome/Edge**: 
   - Open `chrome://extensions/`
   - Enable "Developer mode"
   - Click "Load unpacked"
   - Select the `browser-extension/` folder

2. **Firefox**: 
   - Open `about:debugging`
   - Click "This Firefox"
   - Click "Load Temporary Add-on"
   - Select `browser-extension/manifest.json`

### Usage

1. **Auto-detection**: Automatically analyzes content as you browse
2. **Manual Analysis**: Click the extension icon and select "Analyze Page"
3. **Context Menu**: Right-click selected text → "Analyze selected text"
4. **Real-time Highlighting**: Suspicious content highlighted in red
5. **Confidence Tooltips**: Hover over highlighted content for details

## ⚙️ Configuration

### Environment Variables

```bash
# Core Settings
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4  # Will be updated to gpt-5 when available

# Detection Thresholds
TEXT_AUTHENTICITY_THRESHOLD=0.7
IMAGE_AUTHENTICITY_THRESHOLD=0.8
AUDIO_AUTHENTICITY_THRESHOLD=0.75

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000

# Performance Settings
MAX_FILE_SIZE_MB=50
MAX_BATCH_SIZE=10
PROCESSING_TIMEOUT=300
```

### Custom Configuration

Create a `config.yaml` file:

```yaml
detection:
  text_threshold: 0.7
  image_threshold: 0.8
  audio_threshold: 0.75
  ensemble_weight: 0.6

models:
  text:
    - gpt5_detector
    - perplexity_analyzer
    - linguistic_classifier
  image:
    - cnn_detector
    - frequency_analyzer
    - metadata_inspector

performance:
  max_concurrent: 5
  timeout: 300
  cache_results: true
```

## 🚨 Troubleshooting

### Common Issues

**"OpenAI API key not found"**
```bash
# Make sure your .env file contains:
OPENAI_API_KEY=your_actual_api_key_here

# Or set it as environment variable:
export OPENAI_API_KEY=your_actual_api_key_here
```

**"Could not load image/audio models"**
```bash
# Install additional dependencies:
pip install torch torchvision torchaudio
pip install librosa soundfile
```

**"Browser extension not working"**
- Ensure API server is running on `http://localhost:8000`
- Check browser console for CORS errors
- Verify extension permissions are granted

**"Analysis taking too long"**
- Reduce batch size in settings
- Disable detailed analysis for faster results
- Check your internet connection for API calls

### Performance Optimization

```python
# For faster analysis, disable detailed mode:
result = await detector.analyze_content(
    content="text",
    content_type="text",
    detailed=False,  # Faster analysis
    use_ensemble=False  # Use single best model
)
```

## 📊 Understanding Results

### Authenticity Score
- **0.8 - 1.0**: Very likely human-created
- **0.6 - 0.8**: Probably human-created  
- **0.4 - 0.6**: Uncertain/mixed indicators
- **0.2 - 0.4**: Probably AI-generated
- **0.0 - 0.2**: Very likely AI-generated

### Risk Levels
- **LOW**: High confidence in authenticity
- **MEDIUM**: Some suspicious patterns detected
- **HIGH**: Multiple AI indicators present
- **CRITICAL**: Strong evidence of AI generation

### Model Results
Each detection uses multiple models:
- **GPT-5 Analysis**: Advanced language understanding
- **Perplexity Analysis**: Statistical text patterns
- **CNN Detection**: Deep learning image analysis
- **Frequency Analysis**: Spectral artifact detection
- **Ensemble Voting**: Combined model consensus

## 🎯 Next Steps

1. **Explore the Web Interface**: Try different content types
2. **Test the API**: Integrate with your applications
3. **Install Browser Extension**: Real-time web content analysis
4. **Read Full Documentation**: Advanced features and customization
5. **Join Community**: Report issues and contribute improvements

## 🆘 Need Help?

- **Documentation**: Check the full README.md
- **API Docs**: Visit `http://localhost:8000/docs` when server is running
- **Issues**: Report problems on GitHub Issues
- **Discussions**: Ask questions in GitHub Discussions

---

**Ready to detect AI-generated content? Start with the web interface and explore from there! 🔍**
