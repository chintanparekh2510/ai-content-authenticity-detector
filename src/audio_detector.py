"""
Audio Authenticity Detector for identifying AI-generated speech and audio.
Uses spectral analysis, prosodic features, and neural vocoder detection.
"""

import os
import numpy as np
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
import time
from pathlib import Path

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    from scipy import signal, stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from .utils.config import Config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class AudioAuthenticityDetector:
    """
    Advanced audio authenticity detection using multiple approaches:
    1. Spectral analysis for neural vocoder artifacts
    2. Prosodic feature analysis
    3. Statistical anomaly detection
    4. Voice consistency analysis
    """
    
    def __init__(self, config: Config):
        """Initialize the audio authenticity detector."""
        self.config = config
        
        # Audio processing parameters
        self.sample_rate = 22050
        self.n_fft = 2048
        self.hop_length = 512
        self.n_mels = 128
        
        # Initialize analyzers
        self.spectral_analyzer = SpectralAnalyzer(self.sample_rate, self.n_fft, self.hop_length)
        self.prosodic_analyzer = ProsodicAnalyzer(self.sample_rate)
        self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
        
        logger.info("Audio Authenticity Detector initialized")
    
    async def detect(self, audio_input: Union[str, Path, bytes, np.ndarray], detailed: bool = True) -> Dict[str, Any]:
        """
        Detect if audio is AI-generated using ensemble approach.
        
        Args:
            audio_input: Audio file path, bytes, or numpy array
            detailed: Whether to include detailed analysis
            
        Returns:
            Dictionary with detection results
        """
        start_time = time.time()
        
        try:
            # Load and preprocess audio
            audio_data, sample_rate = self._load_audio(audio_input)
            
            if audio_data is None:
                return {
                    "authenticity_score": 0.5,
                    "confidence": 0.0,
                    "error": "Could not load audio"
                }
            
            # Run multiple detection methods
            detection_results = {}
            
            # 1. Spectral analysis
            spectral_result = await self._spectral_analysis(audio_data, sample_rate)
            detection_results["spectral"] = spectral_result
            
            # 2. Prosodic analysis
            prosodic_result = await self._prosodic_analysis(audio_data, sample_rate)
            detection_results["prosodic"] = prosodic_result
            
            # 3. Neural vocoder detection
            vocoder_result = await self._vocoder_detection(audio_data, sample_rate)
            detection_results["vocoder"] = vocoder_result
            
            # 4. Statistical analysis
            statistical_result = await self._statistical_analysis(audio_data, sample_rate)
            detection_results["statistical"] = statistical_result
            
            # 5. Temporal consistency analysis
            temporal_result = await self._temporal_analysis(audio_data, sample_rate)
            detection_results["temporal"] = temporal_result
            
            # Ensemble voting
            authenticity_score = self._ensemble_voting(detection_results)
            confidence = self._calculate_confidence(detection_results)
            
            analysis_time = time.time() - start_time
            
            result = {
                "authenticity_score": authenticity_score,
                "confidence": confidence,
                "model_results": detection_results,
                "metadata": {
                    "audio_length": len(audio_data) / sample_rate,
                    "sample_rate": sample_rate,
                    "channels": 1,  # We convert to mono
                    "analysis_time": analysis_time
                }
            }
            
            if detailed:
                result["detailed_analysis"] = await self._detailed_analysis(
                    audio_data, sample_rate, detection_results
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in audio detection: {str(e)}")
            return {
                "authenticity_score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _load_audio(self, audio_input: Union[str, Path, bytes, np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[int]]:
        """Load audio from various input formats."""
        try:
            if isinstance(audio_input, (str, Path)):
                # Load from file path
                audio_data, sample_rate = librosa.load(audio_input, sr=self.sample_rate, mono=True)
                
            elif isinstance(audio_input, bytes):
                # Load from bytes (assuming WAV format)
                import io
                audio_data, sample_rate = sf.read(io.BytesIO(audio_input))
                if sample_rate != self.sample_rate:
                    audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=self.sample_rate)
                sample_rate = self.sample_rate
                
            elif isinstance(audio_input, np.ndarray):
                # Already numpy array
                audio_data = audio_input
                sample_rate = self.sample_rate  # Assume target sample rate
                
            else:
                raise ValueError(f"Unsupported audio input type: {type(audio_input)}")
            
            # Ensure mono
            if len(audio_data.shape) > 1:
                audio_data = librosa.to_mono(audio_data.T)
            
            return audio_data, sample_rate
            
        except Exception as e:
            logger.error(f"Error loading audio: {e}")
            return None, None
    
    async def _spectral_analysis(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Analyze spectral characteristics for AI generation artifacts."""
        try:
            analysis = self.spectral_analyzer.analyze(audio_data, sample_rate)
            
            # AI-generated speech often has specific spectral signatures
            indicators = []
            score = 0.5  # Start neutral
            
            # Check spectral rolloff (AI speech often has different high-frequency content)
            spectral_rolloff = analysis.get("spectral_rolloff_mean", 0)
            if spectral_rolloff < 3000:  # Low rolloff might indicate AI generation
                score -= 0.1
                indicators.append("Low spectral rolloff detected")
            elif spectral_rolloff > 8000:  # Very high rolloff is also suspicious
                score -= 0.05
                indicators.append("Unusually high spectral rolloff")
            else:
                score += 0.05
                indicators.append("Normal spectral rolloff")
            
            # Check spectral centroid stability
            centroid_std = analysis.get("spectral_centroid_std", 0)
            if centroid_std < 200:  # Too stable might indicate AI
                score -= 0.1
                indicators.append("Unusually stable spectral centroid")
            
            # Check for neural vocoder artifacts in mel spectrogram
            mel_irregularity = analysis.get("mel_irregularity", 0)
            if mel_irregularity > 0.8:  # High irregularity suggests natural speech
                score += 0.1
                indicators.append("Natural spectral irregularity")
            elif mel_irregularity < 0.3:  # Too regular suggests AI
                score -= 0.15
                indicators.append("Suspiciously regular spectral patterns")
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.6,
                "indicators": indicators,
                "spectral_features": analysis,
                "reasoning": "Spectral analysis for neural vocoder artifacts and generation patterns"
            }
            
        except Exception as e:
            logger.error(f"Spectral analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _prosodic_analysis(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Analyze prosodic features for natural speech patterns."""
        try:
            analysis = self.prosodic_analyzer.analyze(audio_data, sample_rate)
            
            indicators = []
            score = 0.5
            
            # Check pitch variation (natural speech has more variation)
            pitch_variation = analysis.get("pitch_variation", 0)
            if pitch_variation > 0.3:
                score += 0.1
                indicators.append("Natural pitch variation")
            elif pitch_variation < 0.1:
                score -= 0.15
                indicators.append("Unnaturally stable pitch")
            
            # Check rhythm regularity
            rhythm_regularity = analysis.get("rhythm_regularity", 0.5)
            if rhythm_regularity > 0.8:  # Too regular
                score -= 0.1
                indicators.append("Unnaturally regular rhythm")
            elif rhythm_regularity < 0.3:  # Natural irregularity
                score += 0.05
                indicators.append("Natural rhythm variation")
            
            # Check pause patterns
            pause_naturalness = analysis.get("pause_naturalness", 0.5)
            if pause_naturalness > 0.7:
                score += 0.1
                indicators.append("Natural pause patterns")
            elif pause_naturalness < 0.3:
                score -= 0.1
                indicators.append("Unnatural pause patterns")
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.5,
                "indicators": indicators,
                "prosodic_features": analysis,
                "reasoning": "Prosodic analysis for natural speech rhythm and intonation"
            }
            
        except Exception as e:
            logger.error(f"Prosodic analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _vocoder_detection(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Detect neural vocoder artifacts."""
        try:
            # Look for specific artifacts common in neural vocoders
            
            # 1. Phase coherence analysis
            stft = librosa.stft(audio_data, n_fft=self.n_fft, hop_length=self.hop_length)
            phase = np.angle(stft)
            
            # Calculate phase coherence (simplified)
            phase_diff = np.diff(phase, axis=1)
            phase_coherence = np.mean(np.abs(np.cos(phase_diff)))
            
            # 2. High-frequency artifact detection
            # Neural vocoders sometimes produce artifacts in high frequencies
            high_freq_power = np.mean(np.abs(stft[int(len(stft) * 0.8):, :]))
            total_power = np.mean(np.abs(stft))
            high_freq_ratio = high_freq_power / (total_power + 1e-7)
            
            # 3. Temporal consistency check
            # AI-generated audio might have inconsistent temporal patterns
            frame_energy = np.sum(np.abs(stft) ** 2, axis=0)
            energy_variation = np.std(frame_energy) / (np.mean(frame_energy) + 1e-7)
            
            indicators = []
            score = 0.5
            
            # Evaluate indicators
            if phase_coherence > 0.9:  # Too coherent for natural speech
                score -= 0.2
                indicators.append("Unnaturally coherent phase patterns")
            elif phase_coherence < 0.3:  # Very natural
                score += 0.1
                indicators.append("Natural phase incoherence")
            
            if high_freq_ratio < 0.05:  # Missing high frequencies
                score -= 0.1
                indicators.append("Suspicious high-frequency attenuation")
            elif high_freq_ratio > 0.3:  # Too much high frequency content
                score -= 0.05
                indicators.append("Unusual high-frequency content")
            
            if energy_variation < 0.2:  # Too consistent
                score -= 0.1
                indicators.append("Unnaturally consistent energy")
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.4,
                "indicators": indicators,
                "vocoder_features": {
                    "phase_coherence": phase_coherence,
                    "high_freq_ratio": high_freq_ratio,
                    "energy_variation": energy_variation
                },
                "reasoning": "Neural vocoder artifact detection"
            }
            
        except Exception as e:
            logger.error(f"Vocoder detection error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _statistical_analysis(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Statistical analysis of audio patterns."""
        try:
            # Extract statistical features
            features = []
            
            # Basic statistical measures
            features.extend([
                np.mean(audio_data),
                np.std(audio_data),
                np.var(audio_data),
                stats.skew(audio_data),
                stats.kurtosis(audio_data)
            ])
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio_data)[0]
            features.extend([np.mean(zcr), np.std(zcr)])
            
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate)[0]
            features.extend([np.mean(spectral_centroids), np.std(spectral_centroids)])
            
            # MFCC features (first few coefficients)
            mfccs = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=13)
            for i in range(5):  # Use first 5 MFCCs
                features.extend([np.mean(mfccs[i]), np.std(mfccs[i])])
            
            # Use anomaly detection
            feature_array = np.array(features).reshape(1, -1)
            
            try:
                anomaly_score = self.anomaly_detector.fit_predict(feature_array)[0]
                decision_function = self.anomaly_detector.decision_function(feature_array)[0]
                
                # Convert to authenticity score
                authenticity_score = 0.5 + (anomaly_score * 0.2) + (decision_function * 0.1)
                authenticity_score = max(0.0, min(1.0, authenticity_score))
                
            except Exception:
                authenticity_score = 0.5
            
            return {
                "score": authenticity_score,
                "confidence": 0.3,
                "statistical_features": {
                    "feature_count": len(features),
                    "anomaly_score": anomaly_score if 'anomaly_score' in locals() else None
                },
                "reasoning": "Statistical analysis of audio signal patterns"
            }
            
        except Exception as e:
            logger.error(f"Statistical analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _temporal_analysis(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Analyze temporal consistency and patterns."""
        try:
            # Segment the audio into overlapping windows
            window_size = int(0.5 * sample_rate)  # 0.5 second windows
            hop_size = int(0.25 * sample_rate)    # 0.25 second hop
            
            if len(audio_data) < window_size:
                return {
                    "score": 0.5,
                    "confidence": 0.0,
                    "error": "Audio too short for temporal analysis"
                }
            
            # Extract features from each window
            window_features = []
            for i in range(0, len(audio_data) - window_size, hop_size):
                window = audio_data[i:i + window_size]
                
                # Extract simple features
                features = [
                    np.mean(np.abs(window)),  # RMS energy
                    np.std(window),           # Standard deviation
                    np.mean(librosa.feature.zero_crossing_rate(window)[0])  # ZCR
                ]
                
                window_features.append(features)
            
            window_features = np.array(window_features)
            
            # Analyze consistency across windows
            feature_consistency = []
            for i in range(window_features.shape[1]):
                feature_std = np.std(window_features[:, i])
                feature_mean = np.mean(window_features[:, i])
                consistency = feature_std / (feature_mean + 1e-7)
                feature_consistency.append(consistency)
            
            avg_consistency = np.mean(feature_consistency)
            
            # Natural speech has some inconsistency; AI might be too consistent
            score = 0.5
            indicators = []
            
            if avg_consistency < 0.1:  # Too consistent
                score -= 0.15
                indicators.append("Unnaturally consistent temporal features")
            elif avg_consistency > 0.5:  # Natural variation
                score += 0.1
                indicators.append("Natural temporal variation")
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.4,
                "indicators": indicators,
                "temporal_features": {
                    "consistency_score": avg_consistency,
                    "num_windows": len(window_features)
                },
                "reasoning": "Temporal consistency analysis"
            }
            
        except Exception as e:
            logger.error(f"Temporal analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _ensemble_voting(self, detection_results: Dict[str, Dict[str, Any]]) -> float:
        """Combine results from multiple detectors using weighted voting."""
        weights = {
            "spectral": 0.3,     # Spectral analysis
            "prosodic": 0.25,    # Prosodic features
            "vocoder": 0.2,      # Vocoder detection
            "temporal": 0.15,    # Temporal analysis
            "statistical": 0.1   # Statistical analysis
        }
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for detector, result in detection_results.items():
            if detector in weights and "score" in result:
                weight = weights[detector]
                confidence = result.get("confidence", 0.5)
                
                # Adjust weight by confidence
                adjusted_weight = weight * confidence
                
                weighted_sum += result["score"] * adjusted_weight
                total_weight += adjusted_weight
        
        if total_weight > 0:
            return weighted_sum / total_weight
        else:
            return 0.5  # Default neutral score
    
    def _calculate_confidence(self, detection_results: Dict[str, Dict[str, Any]]) -> float:
        """Calculate overall confidence based on agreement between detectors."""
        scores = []
        confidences = []
        
        for result in detection_results.values():
            if "score" in result and "confidence" in result:
                scores.append(result["score"])
                confidences.append(result["confidence"])
        
        if not scores:
            return 0.0
        
        # Agreement measure
        score_variance = np.var(scores) if len(scores) > 1 else 0
        agreement_factor = max(0, 1 - score_variance * 2)
        
        # Average confidence
        avg_confidence = np.mean(confidences)
        
        # Combine
        overall_confidence = (agreement_factor * 0.6 + avg_confidence * 0.4)
        
        return min(1.0, max(0.0, overall_confidence))
    
    async def _detailed_analysis(
        self, 
        audio_data: np.ndarray, 
        sample_rate: int, 
        detection_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate detailed analysis report."""
        
        # Collect indicators
        all_indicators = []
        for detector, result in detection_results.items():
            indicators = result.get("indicators", [])
            all_indicators.extend([f"{detector}: {indicator}" for indicator in indicators])
        
        # Audio statistics
        duration = len(audio_data) / sample_rate
        
        return {
            "audio_statistics": {
                "duration_seconds": duration,
                "sample_rate": sample_rate,
                "total_samples": len(audio_data),
                "rms_energy": float(np.sqrt(np.mean(audio_data ** 2))),
                "dynamic_range": float(np.max(audio_data) - np.min(audio_data))
            },
            "detection_indicators": all_indicators,
            "detector_breakdown": {
                detector: {
                    "score": result.get("score", 0.5),
                    "confidence": result.get("confidence", 0.0),
                    "reasoning": result.get("reasoning", "No reasoning provided")
                }
                for detector, result in detection_results.items()
            },
            "recommendation": self._generate_recommendation(detection_results)
        }
    
    def _generate_recommendation(self, detection_results: Dict[str, Dict[str, Any]]) -> str:
        """Generate recommendation based on detection results."""
        scores = [result.get("score", 0.5) for result in detection_results.values()]
        avg_score = np.mean(scores)
        
        if avg_score >= 0.8:
            return "Audio appears to be authentic human speech with high confidence."
        elif avg_score >= 0.6:
            return "Audio likely authentic, but some AI-like patterns detected."
        elif avg_score >= 0.4:
            return "Audio authenticity uncertain - mixed indicators present."
        elif avg_score >= 0.2:
            return "Audio likely AI-generated with some natural elements."
        else:
            return "Audio appears to be AI-generated with high confidence."


class SpectralAnalyzer:
    """Spectral analysis utilities for audio authenticity detection."""
    
    def __init__(self, sample_rate: int, n_fft: int, hop_length: int):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def analyze(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Perform comprehensive spectral analysis."""
        try:
            # Spectral features
            spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sample_rate)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sample_rate)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sample_rate)[0]
            
            # Mel spectrogram analysis
            mel_spec = librosa.feature.melspectrogram(y=audio_data, sr=sample_rate, n_mels=128)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Calculate mel spectrogram irregularity
            mel_irregularity = np.std(mel_spec_db) / (np.mean(np.abs(mel_spec_db)) + 1e-7)
            
            return {
                "spectral_centroid_mean": float(np.mean(spectral_centroids)),
                "spectral_centroid_std": float(np.std(spectral_centroids)),
                "spectral_rolloff_mean": float(np.mean(spectral_rolloff)),
                "spectral_rolloff_std": float(np.std(spectral_rolloff)),
                "spectral_bandwidth_mean": float(np.mean(spectral_bandwidth)),
                "spectral_bandwidth_std": float(np.std(spectral_bandwidth)),
                "mel_irregularity": float(mel_irregularity)
            }
            
        except Exception as e:
            logger.error(f"Spectral analysis error: {e}")
            return {}


class ProsodicAnalyzer:
    """Prosodic analysis utilities for natural speech detection."""
    
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
    
    def analyze(self, audio_data: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Perform prosodic analysis."""
        try:
            # Pitch extraction (fundamental frequency)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio_data, 
                fmin=librosa.note_to_hz('C2'), 
                fmax=librosa.note_to_hz('C7'),
                sr=sample_rate
            )
            
            # Remove unvoiced frames
            f0_voiced = f0[voiced_flag]
            
            if len(f0_voiced) == 0:
                return {"error": "No voiced segments found"}
            
            # Pitch variation
            pitch_variation = np.std(f0_voiced) / (np.mean(f0_voiced) + 1e-7)
            
            # Rhythm analysis (simplified)
            # Calculate energy envelope
            hop_length = 512
            frame_length = 2048
            energy = librosa.feature.rms(y=audio_data, frame_length=frame_length, hop_length=hop_length)[0]
            
            # Find peaks (approximate syllable boundaries)
            peaks, _ = signal.find_peaks(energy, height=np.mean(energy))
            
            if len(peaks) > 1:
                # Calculate inter-peak intervals
                intervals = np.diff(peaks) * hop_length / sample_rate
                rhythm_regularity = 1.0 - (np.std(intervals) / (np.mean(intervals) + 1e-7))
                rhythm_regularity = max(0.0, min(1.0, rhythm_regularity))
            else:
                rhythm_regularity = 0.5
            
            # Pause analysis (simplified)
            # Find low-energy regions
            energy_threshold = np.mean(energy) * 0.1
            low_energy_frames = energy < energy_threshold
            
            # Calculate pause naturalness (heuristic)
            pause_naturalness = 0.5  # Placeholder - would need more sophisticated analysis
            
            return {
                "pitch_variation": float(pitch_variation),
                "rhythm_regularity": float(rhythm_regularity),
                "pause_naturalness": float(pause_naturalness),
                "f0_mean": float(np.mean(f0_voiced)),
                "f0_std": float(np.std(f0_voiced)),
                "voiced_ratio": float(np.sum(voiced_flag) / len(voiced_flag))
            }
            
        except Exception as e:
            logger.error(f"Prosodic analysis error: {e}")
            return {"error": str(e)}
