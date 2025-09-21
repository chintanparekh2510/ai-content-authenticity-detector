"""
Streamlit Web Interface for AI Content Authenticity Detector.
Provides an intuitive interface for analyzing text, images, and audio content.
"""

import streamlit as st
import asyncio
import tempfile
import os
from pathlib import Path
import json
import time
import base64
from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import numpy as np

# Add src to path
import sys
sys.path.append('src')

from src.authenticity_detector import AuthenticityDetector, DetectionResult
from src.utils.config import Config


# Page configuration
st.set_page_config(
    page_title="AI Content Authenticity Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 1rem 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 18px;
        font-weight: 500;
    }
    .detection-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        margin: 10px 0;
    }
    .authentic-card {
        background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .suspicious-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 15px;
        border-radius: 10px;
        color: #333;
        margin: 10px 0;
    }
    .fake-card {
        background: linear-gradient(135deg, #ff6b6b 0%, #ffa726 100%);
        padding: 15px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #007bff;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = AuthenticityDetector()
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []


def main():
    """Main application function."""
    
    # Header
    st.title("🔍 AI Content Authenticity Detector")
    st.markdown("**Detect AI-generated content across text, images, and audio using advanced ensemble models**")
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Controls")
        
        # Analysis settings
        st.subheader("Analysis Settings")
        detailed_analysis = st.checkbox("Detailed Analysis", value=True, 
                                      help="Include comprehensive breakdown of detection results")
        use_ensemble = st.checkbox("Ensemble Detection", value=True,
                                 help="Use multiple models for higher accuracy")
        
        # Thresholds
        st.subheader("Detection Thresholds")
        text_threshold = st.slider("Text Threshold", 0.0, 1.0, 0.7, 0.05,
                                 help="Authenticity threshold for text content")
        image_threshold = st.slider("Image Threshold", 0.0, 1.0, 0.8, 0.05,
                                  help="Authenticity threshold for images")
        audio_threshold = st.slider("Audio Threshold", 0.0, 1.0, 0.75, 0.05,
                                  help="Authenticity threshold for audio")
        
        # Statistics
        if st.session_state.analysis_history:
            st.subheader("📊 Session Statistics")
            stats = get_session_stats()
            st.metric("Total Analyses", stats['total'])
            st.metric("Avg. Authenticity Score", f"{stats['avg_score']:.2f}")
            st.metric("Processing Time", f"{stats['avg_time']:.2f}s")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Text Analysis", 
        "🖼️ Image Analysis", 
        "🎵 Audio Analysis", 
        "📊 Batch Analysis",
        "📈 History & Insights"
    ])
    
    with tab1:
        text_analysis_tab(detailed_analysis, use_ensemble, text_threshold)
    
    with tab2:
        image_analysis_tab(detailed_analysis, use_ensemble, image_threshold)
    
    with tab3:
        audio_analysis_tab(detailed_analysis, use_ensemble, audio_threshold)
    
    with tab4:
        batch_analysis_tab(detailed_analysis, use_ensemble)
    
    with tab5:
        history_insights_tab()


def text_analysis_tab(detailed: bool, use_ensemble: bool, threshold: float):
    """Text analysis interface."""
    st.header("📝 Text Authenticity Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Input Text")
        
        # Text input options
        input_method = st.radio(
            "Input Method",
            ["Direct Input", "File Upload"],
            horizontal=True
        )
        
        if input_method == "Direct Input":
            text_input = st.text_area(
                "Enter text to analyze:",
                height=200,
                placeholder="Paste or type the text you want to analyze for AI generation..."
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload text file",
                type=['txt', 'md', 'doc', 'docx'],
                help="Supported formats: TXT, MD, DOC, DOCX"
            )
            text_input = ""
            if uploaded_file:
                try:
                    if uploaded_file.type == "text/plain":
                        text_input = str(uploaded_file.read(), "utf-8")
                    else:
                        st.warning("File parsing for this format is not yet implemented. Please use plain text files.")
                except Exception as e:
                    st.error(f"Error reading file: {e}")
        
        # Analysis button
        if st.button("🔍 Analyze Text", type="primary", disabled=not text_input):
            analyze_text(text_input, detailed, use_ensemble, threshold)
    
    with col2:
        st.subheader("Quick Examples")
        
        example_texts = {
            "AI-Generated Style": """
            Artificial intelligence has revolutionized numerous industries and continues to transform the way we approach complex problems. The implementation of machine learning algorithms has enabled organizations to process vast amounts of data efficiently. Furthermore, the integration of neural networks has significantly enhanced predictive capabilities across various domains.
            """,
            "Human-Written Style": """
            I've been thinking a lot about AI lately, and honestly, it's both exciting and a bit scary. Like, yesterday I was talking to my friend about how ChatGPT helped her write her resume, but then we started wondering - is this actually helping us or making us lazy? I don't know, maybe I'm overthinking it.
            """,
            "News Article": """
            The recent breakthrough in quantum computing has sent ripples through the tech industry. Scientists at MIT announced they've achieved a 99.9% error correction rate in their latest quantum processor, marking a significant milestone toward practical quantum computers.
            """
        }
        
        for title, text in example_texts.items():
            if st.button(f"📋 {title}", key=f"example_{title}"):
                st.session_state.example_text = text
                st.rerun()
        
        # Use example text if selected
        if hasattr(st.session_state, 'example_text'):
            if st.button("🔍 Analyze Example", type="primary"):
                analyze_text(st.session_state.example_text, detailed, use_ensemble, threshold)


def image_analysis_tab(detailed: bool, use_ensemble: bool, threshold: float):
    """Image analysis interface."""
    st.header("🖼️ Image Authenticity Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Upload Image")
        
        uploaded_image = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'],
            help="Supported formats: JPG, PNG, BMP, TIFF"
        )
        
        if uploaded_image:
            # Display image
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            st.info(f"**Image Info:** {image.size[0]}x{image.size[1]} pixels, {image.mode} mode")
            
            # Analysis button
            if st.button("🔍 Analyze Image", type="primary"):
                analyze_image(uploaded_image, detailed, use_ensemble, threshold)
    
    with col2:
        st.subheader("Detection Focus")
        st.markdown("""
        **What we detect:**
        - AI-generated images (DALL-E, Midjourney, etc.)
        - Deepfakes and face swaps
        - Style transfer artifacts
        - Neural network generation patterns
        - Metadata inconsistencies
        
        **Analysis Methods:**
        - CNN-based detection models
        - Frequency domain analysis
        - Statistical pattern recognition
        - Metadata inspection
        - Perceptual hashing
        """)


def audio_analysis_tab(detailed: bool, use_ensemble: bool, threshold: float):
    """Audio analysis interface."""
    st.header("🎵 Audio Authenticity Analysis")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Upload Audio")
        
        uploaded_audio = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'flac', 'm4a'],
            help="Supported formats: WAV, MP3, FLAC, M4A"
        )
        
        if uploaded_audio:
            # Display audio player
            st.audio(uploaded_audio, format='audio/wav')
            
            # Audio info
            st.info(f"**File:** {uploaded_audio.name} ({uploaded_audio.size} bytes)")
            
            # Analysis button
            if st.button("🔍 Analyze Audio", type="primary"):
                analyze_audio(uploaded_audio, detailed, use_ensemble, threshold)
    
    with col2:
        st.subheader("Detection Focus")
        st.markdown("""
        **What we detect:**
        - AI-generated speech (voice cloning)
        - Neural vocoder artifacts
        - Synthetic voice patterns
        - Unnatural prosodic features
        - Spectral inconsistencies
        
        **Analysis Methods:**
        - Spectral analysis
        - Prosodic feature extraction
        - Neural vocoder detection
        - Temporal consistency analysis
        - Statistical pattern analysis
        """)


def batch_analysis_tab(detailed: bool, use_ensemble: bool):
    """Batch analysis interface."""
    st.header("📊 Batch Content Analysis")
    
    st.markdown("Analyze multiple files simultaneously for efficient content verification.")
    
    # File uploader for multiple files
    uploaded_files = st.file_uploader(
        "Upload multiple files",
        type=['txt', 'jpg', 'jpeg', 'png', 'wav', 'mp3'],
        accept_multiple_files=True,
        help="Upload multiple text, image, or audio files for batch analysis"
    )
    
    if uploaded_files:
        st.subheader(f"📁 {len(uploaded_files)} files uploaded")
        
        # Display file list
        file_data = []
        for file in uploaded_files:
            file_type = get_file_type(file.name)
            file_data.append({
                "Filename": file.name,
                "Type": file_type,
                "Size": f"{file.size:,} bytes"
            })
        
        df = pd.DataFrame(file_data)
        st.dataframe(df, use_container_width=True)
        
        # Analysis settings for batch
        col1, col2, col3 = st.columns(3)
        with col1:
            max_concurrent = st.number_input("Max Concurrent", 1, 10, 3)
        with col2:
            timeout = st.number_input("Timeout (seconds)", 30, 300, 120)
        with col3:
            export_format = st.selectbox("Export Format", ["JSON", "CSV"])
        
        # Batch analysis button
        if st.button("🔍 Analyze All Files", type="primary"):
            analyze_batch(uploaded_files, detailed, use_ensemble, max_concurrent)


def history_insights_tab():
    """History and insights interface."""
    st.header("📈 Analysis History & Insights")
    
    if not st.session_state.analysis_history:
        st.info("No analysis history yet. Start analyzing content to see insights here!")
        return
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    stats = get_session_stats()
    
    with col1:
        st.metric("Total Analyses", stats['total'])
    with col2:
        st.metric("Authentic Content", f"{stats['authentic_count']} ({stats['authentic_pct']:.1f}%)")
    with col3:
        st.metric("Suspicious Content", f"{stats['suspicious_count']} ({stats['suspicious_pct']:.1f}%)")
    with col4:
        st.metric("Avg. Processing Time", f"{stats['avg_time']:.2f}s")
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        # Authenticity score distribution
        scores = [item['result'].authenticity_score for item in st.session_state.analysis_history]
        fig = px.histogram(
            x=scores,
            nbins=20,
            title="Authenticity Score Distribution",
            labels={'x': 'Authenticity Score', 'y': 'Count'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Content type breakdown
        content_types = [item['content_type'] for item in st.session_state.analysis_history]
        type_counts = pd.Series(content_types).value_counts()
        
        fig = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title="Content Type Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Recent analyses table
    st.subheader("Recent Analyses")
    
    recent_data = []
    for item in st.session_state.analysis_history[-10:]:  # Last 10 analyses
        result = item['result']
        recent_data.append({
            "Timestamp": item['timestamp'].strftime("%Y-%m-%d %H:%M:%S"),
            "Type": item['content_type'],
            "Authenticity Score": f"{result.authenticity_score:.3f}",
            "Confidence": f"{result.confidence:.3f}",
            "Risk Level": result.risk_level,
            "Processing Time": f"{result.analysis_time:.2f}s"
        })
    
    if recent_data:
        df = pd.DataFrame(recent_data)
        st.dataframe(df, use_container_width=True)
    
    # Export history
    if st.button("📥 Export Analysis History"):
        export_data = []
        for item in st.session_state.analysis_history:
            result = item['result']
            export_data.append({
                "timestamp": item['timestamp'].isoformat(),
                "content_type": item['content_type'],
                "authenticity_score": result.authenticity_score,
                "confidence": result.confidence,
                "risk_level": result.risk_level,
                "analysis_time": result.analysis_time,
                "is_authentic": result.is_authentic
            })
        
        json_str = json.dumps(export_data, indent=2)
        st.download_button(
            "Download History (JSON)",
            json_str,
            "analysis_history.json",
            "application/json"
        )


async def analyze_text(text: str, detailed: bool, use_ensemble: bool, threshold: float):
    """Analyze text content."""
    with st.spinner("🔍 Analyzing text content..."):
        try:
            result = await st.session_state.detector.analyze_content(
                content=text,
                content_type="text",
                detailed=detailed,
                use_ensemble=use_ensemble
            )
            
            display_results(result, "text", threshold)
            
            # Add to history
            st.session_state.analysis_history.append({
                'timestamp': pd.Timestamp.now(),
                'content_type': 'text',
                'result': result
            })
            
        except Exception as e:
            st.error(f"Error analyzing text: {str(e)}")


def analyze_image(uploaded_file, detailed: bool, use_ensemble: bool, threshold: float):
    """Analyze image content."""
    with st.spinner("🔍 Analyzing image content..."):
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Run analysis
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            result = loop.run_until_complete(
                st.session_state.detector.analyze_content(
                    content=tmp_file_path,
                    content_type="image",
                    detailed=detailed,
                    use_ensemble=use_ensemble
                )
            )
            
            display_results(result, "image", threshold)
            
            # Add to history
            st.session_state.analysis_history.append({
                'timestamp': pd.Timestamp.now(),
                'content_type': 'image',
                'result': result
            })
            
            # Clean up
            os.unlink(tmp_file_path)
            
        except Exception as e:
            st.error(f"Error analyzing image: {str(e)}")


def analyze_audio(uploaded_file, detailed: bool, use_ensemble: bool, threshold: float):
    """Analyze audio content."""
    with st.spinner("🔍 Analyzing audio content..."):
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Run analysis
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            result = loop.run_until_complete(
                st.session_state.detector.analyze_content(
                    content=tmp_file_path,
                    content_type="audio",
                    detailed=detailed,
                    use_ensemble=use_ensemble
                )
            )
            
            display_results(result, "audio", threshold)
            
            # Add to history
            st.session_state.analysis_history.append({
                'timestamp': pd.Timestamp.now(),
                'content_type': 'audio',
                'result': result
            })
            
            # Clean up
            os.unlink(tmp_file_path)
            
        except Exception as e:
            st.error(f"Error analyzing audio: {str(e)}")


def analyze_batch(uploaded_files, detailed: bool, use_ensemble: bool, max_concurrent: int):
    """Analyze multiple files in batch."""
    with st.spinner(f"🔍 Analyzing {len(uploaded_files)} files..."):
        try:
            # Prepare batch items
            batch_items = []
            temp_files = []
            
            for file in uploaded_files:
                # Create temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(file.getvalue())
                    temp_files.append(tmp_file.name)
                
                file_type = get_file_type(file.name)
                batch_items.append({
                    "content": tmp_file.name,
                    "type": file_type,
                    "detailed": detailed,
                    "use_ensemble": use_ensemble,
                    "filename": file.name
                })
            
            # Run batch analysis
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
            results = loop.run_until_complete(
                st.session_state.detector.batch_analyze(batch_items, max_concurrent)
            )
            
            # Display batch results
            display_batch_results(results, batch_items)
            
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    os.unlink(temp_file)
                except:
                    pass
            
        except Exception as e:
            st.error(f"Error in batch analysis: {str(e)}")


def display_results(result: DetectionResult, content_type: str, threshold: float):
    """Display analysis results."""
    
    # Main result card
    score = result.authenticity_score
    confidence = result.confidence
    risk_level = result.risk_level
    
    if score >= threshold:
        card_class = "authentic-card"
        status = "✅ AUTHENTIC"
        description = "Content appears to be human-created"
    elif score >= 0.4:
        card_class = "suspicious-card"
        status = "⚠️ SUSPICIOUS"
        description = "Content authenticity uncertain"
    else:
        card_class = "fake-card"
        status = "❌ AI-GENERATED"
        description = "Content appears to be AI-generated"
    
    st.markdown(f"""
    <div class="{card_class}">
        <h2>{status}</h2>
        <h3>Authenticity Score: {score:.1%}</h3>
        <p><strong>Confidence:</strong> {confidence:.1%} | <strong>Risk Level:</strong> {risk_level}</p>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Authenticity Score", f"{score:.1%}")
    with col2:
        st.metric("Confidence Level", f"{confidence:.1%}")
    with col3:
        st.metric("Risk Assessment", risk_level)
    with col4:
        st.metric("Analysis Time", f"{result.analysis_time:.2f}s")
    
    # Model breakdown
    if result.model_results:
        st.subheader("🤖 Model Breakdown")
        
        model_data = []
        for model_name, model_result in result.model_results.items():
            if isinstance(model_result, dict) and "score" in model_result:
                model_data.append({
                    "Model": model_name.title(),
                    "Score": f"{model_result['score']:.3f}",
                    "Confidence": f"{model_result.get('confidence', 0):.3f}",
                    "Reasoning": model_result.get('reasoning', 'No reasoning provided')[:100] + "..."
                })
        
        if model_data:
            df = pd.DataFrame(model_data)
            st.dataframe(df, use_container_width=True)
            
            # Model scores chart
            scores = [float(item['Score']) for item in model_data]
            models = [item['Model'] for item in model_data]
            
            fig = go.Figure(data=go.Bar(x=models, y=scores, marker_color='lightblue'))
            fig.update_layout(
                title="Model Scores Comparison",
                xaxis_title="Detection Models",
                yaxis_title="Authenticity Score",
                yaxis=dict(range=[0, 1])
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Detailed analysis
    if hasattr(result, 'detailed_analysis') and result.detailed_analysis:
        with st.expander("📊 Detailed Analysis"):
            
            detailed = result.detailed_analysis
            
            # Detection indicators
            if 'detection_indicators' in detailed:
                st.subheader("🔍 Detection Indicators")
                for indicator in detailed['detection_indicators']:
                    st.write(f"• {indicator}")
            
            # Statistics
            if content_type == 'text' and 'text_statistics' in detailed:
                stats = detailed['text_statistics']
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Character Count", f"{stats.get('character_count', 0):,}")
                    st.metric("Word Count", f"{stats.get('word_count', 0):,}")
                with col2:
                    st.metric("Sentence Count", f"{stats.get('sentence_count', 0):,}")
                    st.metric("Avg. Word Length", f"{stats.get('avg_word_length', 0):.1f}")
            
            # Recommendation
            if 'recommendation' in detailed:
                st.info(f"**Recommendation:** {detailed['recommendation']}")


def display_batch_results(results: list, batch_items: list):
    """Display batch analysis results."""
    st.subheader("📊 Batch Analysis Results")
    
    # Summary statistics
    authentic_count = sum(1 for r in results if r.authenticity_score >= 0.7)
    suspicious_count = sum(1 for r in results if 0.4 <= r.authenticity_score < 0.7)
    fake_count = sum(1 for r in results if r.authenticity_score < 0.4)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Files", len(results))
    with col2:
        st.metric("Authentic", f"{authentic_count} ({authentic_count/len(results)*100:.1f}%)")
    with col3:
        st.metric("Suspicious", f"{suspicious_count} ({suspicious_count/len(results)*100:.1f}%)")
    with col4:
        st.metric("AI-Generated", f"{fake_count} ({fake_count/len(results)*100:.1f}%)")
    
    # Results table
    batch_data = []
    for i, (result, item) in enumerate(zip(results, batch_items)):
        status = "✅ Authentic" if result.authenticity_score >= 0.7 else \
                "⚠️ Suspicious" if result.authenticity_score >= 0.4 else "❌ AI-Generated"
        
        batch_data.append({
            "Filename": item['filename'],
            "Type": item['type'].title(),
            "Status": status,
            "Authenticity Score": f"{result.authenticity_score:.3f}",
            "Confidence": f"{result.confidence:.3f}",
            "Risk Level": result.risk_level,
            "Processing Time": f"{result.analysis_time:.2f}s"
        })
    
    df = pd.DataFrame(batch_data)
    st.dataframe(df, use_container_width=True)
    
    # Export results
    if st.button("📥 Export Batch Results"):
        export_data = st.session_state.detector.export_results(results, "json")
        st.download_button(
            "Download Results (JSON)",
            export_data,
            "batch_analysis_results.json",
            "application/json"
        )


def get_file_type(filename: str) -> str:
    """Determine file type based on extension."""
    ext = filename.lower().split('.')[-1]
    
    if ext in ['txt', 'md', 'doc', 'docx']:
        return 'text'
    elif ext in ['jpg', 'jpeg', 'png', 'bmp', 'tiff']:
        return 'image'
    elif ext in ['wav', 'mp3', 'flac', 'm4a']:
        return 'audio'
    else:
        return 'unknown'


def get_session_stats() -> dict:
    """Calculate session statistics."""
    if not st.session_state.analysis_history:
        return {
            'total': 0,
            'authentic_count': 0,
            'suspicious_count': 0,
            'fake_count': 0,
            'authentic_pct': 0,
            'suspicious_pct': 0,
            'fake_pct': 0,
            'avg_score': 0,
            'avg_time': 0
        }
    
    results = [item['result'] for item in st.session_state.analysis_history]
    scores = [r.authenticity_score for r in results]
    times = [r.analysis_time for r in results]
    
    authentic_count = sum(1 for s in scores if s >= 0.7)
    suspicious_count = sum(1 for s in scores if 0.4 <= s < 0.7)
    fake_count = sum(1 for s in scores if s < 0.4)
    total = len(scores)
    
    return {
        'total': total,
        'authentic_count': authentic_count,
        'suspicious_count': suspicious_count,
        'fake_count': fake_count,
        'authentic_pct': (authentic_count / total * 100) if total > 0 else 0,
        'suspicious_pct': (suspicious_count / total * 100) if total > 0 else 0,
        'fake_pct': (fake_count / total * 100) if total > 0 else 0,
        'avg_score': np.mean(scores) if scores else 0,
        'avg_time': np.mean(times) if times else 0
    }


if __name__ == "__main__":
    main()
