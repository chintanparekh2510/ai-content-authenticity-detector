"""
Image Authenticity Detector for identifying AI-generated images and deepfakes.
Uses multiple detection models and techniques for comprehensive analysis.
"""

import os
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

import numpy as np
from typing import Dict, List, Optional, Any, Union, Tuple
import logging
import time
from pathlib import Path
import base64
from io import BytesIO

from PIL import Image, ExifTags

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.ensemble import IsolationForest
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from scipy import fftpack
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import imagehash
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False

from .utils.config import Config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


class ImageAuthenticityDetector:
    """
    Advanced image authenticity detection using multiple approaches:
    1. CNN-based deep learning models
    2. Frequency domain analysis
    3. Metadata inspection
    4. Statistical anomaly detection
    """
    
    def __init__(self, config: Config):
        """Initialize the image authenticity detector."""
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize models and analyzers
        self._init_models()
        
        # Image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        logger.info(f"Image Authenticity Detector initialized on {self.device}")
    
    def _init_models(self):
        """Initialize detection models."""
        try:
            # For now, we'll use a placeholder CNN model
            # In production, you would load pre-trained deepfake detection models
            self.cnn_model = self._load_cnn_model()
            
            # Frequency analysis detector
            self.frequency_detector = FrequencyAnalyzer()
            
            # Metadata analyzer
            self.metadata_analyzer = MetadataAnalyzer()
            
            # Statistical anomaly detector
            self.anomaly_detector = IsolationForest(contamination=0.1, random_state=42)
            
            logger.info("Image detection models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error initializing image models: {e}")
            raise
    
    def _load_cnn_model(self):
        """Load CNN model for deepfake detection."""
        # This is a placeholder - in production, you would load a pre-trained model
        # such as FaceForensics++, DeeperForensics, or other deepfake detection models
        
        try:
            # Try to load a pre-trained model (placeholder)
            import torchvision.models as models
            model = models.resnet50(pretrained=True)
            
            # Modify the final layer for binary classification (real/fake)
            model.fc = torch.nn.Linear(model.fc.in_features, 2)
            model.eval()
            model.to(self.device)
            
            return model
            
        except Exception as e:
            logger.warning(f"Could not load specialized deepfake model: {e}")
            return None
    
    async def detect(self, image_input: Union[str, Path, bytes, np.ndarray], detailed: bool = True) -> Dict[str, Any]:
        """
        Detect if image is AI-generated using ensemble approach.
        
        Args:
            image_input: Image file path, bytes, or numpy array
            detailed: Whether to include detailed analysis
            
        Returns:
            Dictionary with detection results
        """
        start_time = time.time()
        
        try:
            # Load and preprocess image
            image_array, pil_image = self._load_image(image_input)
            
            if image_array is None:
                return {
                    "authenticity_score": 0.5,
                    "confidence": 0.0,
                    "error": "Could not load image"
                }
            
            # Run multiple detection methods
            detection_results = {}
            
            # 1. CNN-based detection
            if self.cnn_model:
                cnn_result = await self._cnn_analysis(image_array, pil_image)
                detection_results["cnn"] = cnn_result
            
            # 2. Frequency domain analysis
            frequency_result = await self._frequency_analysis(image_array)
            detection_results["frequency"] = frequency_result
            
            # 3. Metadata analysis
            metadata_result = await self._metadata_analysis(pil_image, image_input)
            detection_results["metadata"] = metadata_result
            
            # 4. Statistical analysis
            statistical_result = await self._statistical_analysis(image_array)
            detection_results["statistical"] = statistical_result
            
            # 5. Perceptual hash analysis
            hash_result = await self._hash_analysis(pil_image)
            detection_results["hash"] = hash_result
            
            # Ensemble voting
            authenticity_score = self._ensemble_voting(detection_results)
            confidence = self._calculate_confidence(detection_results)
            
            analysis_time = time.time() - start_time
            
            result = {
                "authenticity_score": authenticity_score,
                "confidence": confidence,
                "model_results": detection_results,
                "metadata": {
                    "image_shape": image_array.shape,
                    "file_size": len(image_input) if isinstance(image_input, bytes) else "unknown",
                    "analysis_time": analysis_time
                }
            }
            
            if detailed:
                result["detailed_analysis"] = await self._detailed_analysis(
                    image_array, pil_image, detection_results
                )
            
            return result
            
        except Exception as e:
            logger.error(f"Error in image detection: {str(e)}")
            return {
                "authenticity_score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _load_image(self, image_input: Union[str, Path, bytes, np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[Image.Image]]:
        """Load image from various input formats."""
        try:
            if isinstance(image_input, (str, Path)):
                # Load from file path
                pil_image = Image.open(image_input).convert('RGB')
                image_array = np.array(pil_image)
                
            elif isinstance(image_input, bytes):
                # Load from bytes
                pil_image = Image.open(BytesIO(image_input)).convert('RGB')
                image_array = np.array(pil_image)
                
            elif isinstance(image_input, np.ndarray):
                # Already numpy array
                image_array = image_input
                pil_image = Image.fromarray(image_array)
                
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
            
            return image_array, pil_image
            
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return None, None
    
    async def _cnn_analysis(self, image_array: np.ndarray, pil_image: Image.Image) -> Dict[str, Any]:
        """Analyze image using CNN-based deepfake detection."""
        try:
            if not self.cnn_model:
                return {
                    "score": 0.5,
                    "confidence": 0.0,
                    "error": "CNN model not available"
                }
            
            # Preprocess image
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            # Get model prediction
            with torch.no_grad():
                outputs = self.cnn_model(input_tensor)
                probabilities = F.softmax(outputs, dim=1)
                
                # Assuming class 0 = fake, class 1 = real
                real_prob = probabilities[0][1].item()
                fake_prob = probabilities[0][0].item()
            
            return {
                "score": real_prob,
                "confidence": max(real_prob, fake_prob),
                "real_probability": real_prob,
                "fake_probability": fake_prob,
                "reasoning": f"CNN model prediction: {real_prob:.3f} real, {fake_prob:.3f} fake"
            }
            
        except Exception as e:
            logger.error(f"CNN analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _frequency_analysis(self, image_array: np.ndarray) -> Dict[str, Any]:
        """Analyze image in frequency domain for generation artifacts."""
        try:
            # Convert to grayscale for frequency analysis
            if len(image_array.shape) == 3:
                gray_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray_image = image_array
            
            # Perform DCT analysis
            dct_analysis = self.frequency_detector.analyze_dct(gray_image)
            
            # Perform FFT analysis
            fft_analysis = self.frequency_detector.analyze_fft(gray_image)
            
            # Combine frequency domain indicators
            frequency_score = (dct_analysis["authenticity_score"] + 
                             fft_analysis["authenticity_score"]) / 2
            
            return {
                "score": frequency_score,
                "confidence": 0.6,
                "dct_analysis": dct_analysis,
                "fft_analysis": fft_analysis,
                "reasoning": "Frequency domain analysis for compression artifacts and generation patterns"
            }
            
        except Exception as e:
            logger.error(f"Frequency analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _metadata_analysis(self, pil_image: Image.Image, image_input: Union[str, Path, bytes, np.ndarray]) -> Dict[str, Any]:
        """Analyze image metadata for generation indicators."""
        try:
            metadata_info = self.metadata_analyzer.analyze(pil_image, image_input)
            
            # Score based on metadata indicators
            score = 0.5  # Neutral starting point
            indicators = []
            
            # Check for AI generation indicators in metadata
            if metadata_info.get("has_exif", False):
                score += 0.1  # Real images more likely to have EXIF
                indicators.append("EXIF data present")
            else:
                score -= 0.1
                indicators.append("No EXIF data")
            
            # Check software info
            software = metadata_info.get("software", "").lower()
            if any(ai_tool in software for ai_tool in ["midjourney", "dalle", "stable diffusion", "gan"]):
                score -= 0.3
                indicators.append(f"AI generation software detected: {software}")
            
            # Check for unusual dimensions (AI often generates specific sizes)
            width, height = metadata_info.get("dimensions", (0, 0))
            if width == height and width in [512, 1024, 2048]:  # Common AI generation sizes
                score -= 0.1
                indicators.append(f"Suspicious dimensions: {width}x{height}")
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.4,
                "metadata_info": metadata_info,
                "indicators": indicators,
                "reasoning": "Metadata analysis for generation software and camera information"
            }
            
        except Exception as e:
            logger.error(f"Metadata analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _statistical_analysis(self, image_array: np.ndarray) -> Dict[str, Any]:
        """Statistical analysis of pixel patterns."""
        try:
            features = []
            
            # Calculate statistical features
            for channel in range(min(3, image_array.shape[2] if len(image_array.shape) == 3 else 1)):
                if len(image_array.shape) == 3:
                    channel_data = image_array[:, :, channel].flatten()
                else:
                    channel_data = image_array.flatten()
                
                features.extend([
                    np.mean(channel_data),
                    np.std(channel_data),
                    np.var(channel_data),
                    np.median(channel_data)
                ])
            
            # Add texture features
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            
            # Calculate local binary patterns (simplified)
            lbp_features = self._calculate_lbp_features(gray)
            features.extend(lbp_features)
            
            # Use anomaly detection to identify unusual patterns
            feature_array = np.array(features).reshape(1, -1)
            
            # For first use, fit on the current image (not ideal, but works for demo)
            try:
                anomaly_score = self.anomaly_detector.fit_predict(feature_array)[0]
                decision_function = self.anomaly_detector.decision_function(feature_array)[0]
                
                # Convert anomaly score to authenticity score
                # Anomaly score: -1 = anomaly (fake), 1 = normal (real)
                authenticity_score = 0.5 + (anomaly_score * 0.3) + (decision_function * 0.2)
                authenticity_score = max(0.0, min(1.0, authenticity_score))
                
            except Exception:
                # Fallback to simple statistical heuristics
                authenticity_score = 0.5
            
            return {
                "score": authenticity_score,
                "confidence": 0.3,
                "statistical_features": {
                    "feature_count": len(features),
                    "anomaly_score": anomaly_score if 'anomaly_score' in locals() else None
                },
                "reasoning": "Statistical analysis of pixel distributions and texture patterns"
            }
            
        except Exception as e:
            logger.error(f"Statistical analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _calculate_lbp_features(self, gray_image: np.ndarray) -> List[float]:
        """Calculate simplified Local Binary Pattern features."""
        try:
            # Simplified LBP calculation
            height, width = gray_image.shape
            lbp_image = np.zeros_like(gray_image)
            
            # Sample a smaller region for efficiency
            step = max(1, min(height, width) // 50)
            
            for i in range(step, height - step, step):
                for j in range(step, width - step, step):
                    center = gray_image[i, j]
                    pattern = 0
                    
                    # Check 8 neighbors (simplified)
                    neighbors = [
                        gray_image[i-1, j-1], gray_image[i-1, j], gray_image[i-1, j+1],
                        gray_image[i, j+1], gray_image[i+1, j+1], gray_image[i+1, j],
                        gray_image[i+1, j-1], gray_image[i, j-1]
                    ]
                    
                    for k, neighbor in enumerate(neighbors):
                        if neighbor >= center:
                            pattern |= (1 << k)
                    
                    lbp_image[i, j] = pattern
            
            # Calculate histogram of LBP patterns
            hist, _ = np.histogram(lbp_image.flatten(), bins=32, range=(0, 256))
            hist = hist / (hist.sum() + 1e-7)  # Normalize
            
            return hist.tolist()
            
        except Exception as e:
            logger.error(f"LBP calculation error: {e}")
            return [0.0] * 32  # Return zeros on error
    
    async def _hash_analysis(self, pil_image: Image.Image) -> Dict[str, Any]:
        """Analyze image using perceptual hashing."""
        try:
            # Calculate different types of hashes
            ahash = imagehash.average_hash(pil_image)
            phash = imagehash.phash(pil_image)
            dhash = imagehash.dhash(pil_image)
            whash = imagehash.whash(pil_image)
            
            # For now, we'll use hash consistency as an indicator
            # In practice, you'd compare against known AI-generated image hashes
            
            hash_info = {
                "average_hash": str(ahash),
                "perceptual_hash": str(phash),
                "difference_hash": str(dhash),
                "wavelet_hash": str(whash)
            }
            
            # Simple heuristic: very similar hashes might indicate generation patterns
            # This is a placeholder - real implementation would use hash databases
            score = 0.5  # Neutral score for now
            
            return {
                "score": score,
                "confidence": 0.2,
                "hash_info": hash_info,
                "reasoning": "Perceptual hash analysis for duplicate detection"
            }
            
        except Exception as e:
            logger.error(f"Hash analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _ensemble_voting(self, detection_results: Dict[str, Dict[str, Any]]) -> float:
        """Combine results from multiple detectors using weighted voting."""
        weights = {
            "cnn": 0.4,          # Highest weight for CNN-based detection
            "frequency": 0.25,    # Frequency analysis
            "statistical": 0.15,  # Statistical analysis
            "metadata": 0.15,     # Metadata analysis
            "hash": 0.05         # Hash analysis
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
        
        # Agreement measure (lower variance = higher agreement)
        score_variance = np.var(scores) if len(scores) > 1 else 0
        agreement_factor = max(0, 1 - score_variance * 2)
        
        # Average confidence of individual detectors
        avg_confidence = np.mean(confidences)
        
        # Combine agreement and individual confidences
        overall_confidence = (agreement_factor * 0.6 + avg_confidence * 0.4)
        
        return min(1.0, max(0.0, overall_confidence))
    
    async def _detailed_analysis(
        self, 
        image_array: np.ndarray, 
        pil_image: Image.Image, 
        detection_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Generate detailed analysis report."""
        
        # Collect indicators
        all_indicators = []
        for detector, result in detection_results.items():
            indicators = result.get("indicators", [])
            all_indicators.extend([f"{detector}: {indicator}" for indicator in indicators])
        
        # Image statistics
        height, width = image_array.shape[:2]
        channels = image_array.shape[2] if len(image_array.shape) == 3 else 1
        
        return {
            "image_statistics": {
                "dimensions": f"{width}x{height}",
                "channels": channels,
                "total_pixels": width * height,
                "mean_brightness": float(np.mean(image_array)),
                "brightness_std": float(np.std(image_array))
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
            return "Image appears to be authentic with high confidence."
        elif avg_score >= 0.6:
            return "Image likely authentic, but some suspicious patterns detected."
        elif avg_score >= 0.4:
            return "Image authenticity uncertain - mixed indicators present."
        elif avg_score >= 0.2:
            return "Image likely AI-generated with some authentic elements."
        else:
            return "Image appears to be AI-generated with high confidence."


class FrequencyAnalyzer:
    """Frequency domain analysis for detecting AI generation artifacts."""
    
    def analyze_dct(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze DCT coefficients for compression artifacts."""
        try:
            # Apply DCT
            dct = cv2.dct(np.float32(image))
            
            # Analyze coefficient distribution
            dct_flat = dct.flatten()
            
            # Calculate features
            high_freq_energy = np.sum(np.abs(dct_flat[len(dct_flat)//2:]))
            total_energy = np.sum(np.abs(dct_flat))
            high_freq_ratio = high_freq_energy / (total_energy + 1e-7)
            
            # AI-generated images often have different frequency distributions
            # This is a simplified heuristic
            authenticity_score = 0.5 + (high_freq_ratio - 0.1) * 2
            authenticity_score = max(0.0, min(1.0, authenticity_score))
            
            return {
                "authenticity_score": authenticity_score,
                "high_freq_ratio": high_freq_ratio,
                "total_energy": total_energy
            }
            
        except Exception as e:
            logger.error(f"DCT analysis error: {e}")
            return {"authenticity_score": 0.5, "error": str(e)}
    
    def analyze_fft(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze FFT for periodic patterns common in AI generation."""
        try:
            # Apply FFT
            fft = np.fft.fft2(image)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shift)
            
            # Look for periodic patterns
            # AI-generated images sometimes have subtle periodic artifacts
            
            # Calculate radial average
            center = np.array(magnitude.shape) // 2
            y, x = np.ogrid[:magnitude.shape[0], :magnitude.shape[1]]
            r = np.sqrt((x - center[1])**2 + (y - center[0])**2)
            
            # Simplified analysis - in practice, you'd look for specific patterns
            radial_profile = np.bincount(r.astype(int), magnitude.flatten())
            radial_profile = radial_profile / np.sum(radial_profile)
            
            # Heuristic: look for unusual frequency patterns
            authenticity_score = 0.5  # Placeholder
            
            return {
                "authenticity_score": authenticity_score,
                "frequency_features": {
                    "dc_component": float(magnitude[center[0], center[1]]),
                    "high_freq_energy": float(np.sum(magnitude[magnitude > np.percentile(magnitude, 90)]))
                }
            }
            
        except Exception as e:
            logger.error(f"FFT analysis error: {e}")
            return {"authenticity_score": 0.5, "error": str(e)}


class MetadataAnalyzer:
    """Metadata analysis for detecting AI generation indicators."""
    
    def analyze(self, pil_image: Image.Image, image_input: Union[str, Path, bytes, np.ndarray]) -> Dict[str, Any]:
        """Analyze image metadata."""
        try:
            metadata = {}
            
            # Get basic image info
            metadata["format"] = pil_image.format
            metadata["mode"] = pil_image.mode
            metadata["dimensions"] = pil_image.size
            
            # Extract EXIF data
            exif_data = {}
            if hasattr(pil_image, '_getexif') and pil_image._getexif() is not None:
                exif = pil_image._getexif()
                for tag_id, value in exif.items():
                    tag = ExifTags.TAGS.get(tag_id, tag_id)
                    exif_data[tag] = value
            
            metadata["exif"] = exif_data
            metadata["has_exif"] = len(exif_data) > 0
            
            # Check for software information
            metadata["software"] = exif_data.get("Software", "")
            metadata["camera_make"] = exif_data.get("Make", "")
            metadata["camera_model"] = exif_data.get("Model", "")
            
            # File size (if available)
            if isinstance(image_input, (str, Path)):
                try:
                    file_size = os.path.getsize(image_input)
                    metadata["file_size"] = file_size
                except:
                    metadata["file_size"] = None
            
            return metadata
            
        except Exception as e:
            logger.error(f"Metadata analysis error: {e}")
            return {"error": str(e)}
