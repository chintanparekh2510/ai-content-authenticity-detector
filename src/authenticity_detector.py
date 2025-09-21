"""
Main Authenticity Detector that orchestrates multi-modal AI content detection.
Uses ensemble approach combining multiple detection models for maximum accuracy.
"""

import os
import asyncio
import logging
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
from pathlib import Path
import json
import time

from .text_detector import TextAuthenticityDetector
from .image_detector import ImageAuthenticityDetector
from .audio_detector import AudioAuthenticityDetector
from .utils.config import Config
from .utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class DetectionResult:
    """Result of authenticity detection analysis."""
    content_type: str
    authenticity_score: float  # 0.0 = definitely AI-generated, 1.0 = definitely human-created
    confidence: float  # 0.0 = low confidence, 1.0 = high confidence
    analysis_time: float
    detailed_analysis: Dict[str, Any]
    model_results: Dict[str, float]
    metadata: Dict[str, Any]
    
    @property
    def is_authentic(self) -> bool:
        """Returns True if content is likely human-created."""
        return self.authenticity_score >= 0.5
    
    @property
    def risk_level(self) -> str:
        """Returns risk level based on authenticity score."""
        if self.authenticity_score >= 0.8:
            return "LOW"
        elif self.authenticity_score >= 0.5:
            return "MEDIUM"
        elif self.authenticity_score >= 0.2:
            return "HIGH"
        else:
            return "CRITICAL"


class AuthenticityDetector:
    """
    Main class for detecting AI-generated content across multiple modalities.
    Combines text, image, and audio detection capabilities with ensemble voting.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the Authenticity Detector.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = Config(config_path)
        
        # Initialize specialized detectors
        self.text_detector = TextAuthenticityDetector(self.config)
        self.image_detector = ImageAuthenticityDetector(self.config)
        self.audio_detector = AudioAuthenticityDetector(self.config)
        
        # Detection statistics
        self.total_analyses = 0
        self.detection_stats = {
            "text": {"count": 0, "avg_score": 0.0, "avg_time": 0.0},
            "image": {"count": 0, "avg_score": 0.0, "avg_time": 0.0},
            "audio": {"count": 0, "avg_score": 0.0, "avg_time": 0.0}
        }
        
        logger.info("Authenticity Detector initialized successfully")
    
    async def analyze_content(
        self, 
        content: Union[str, bytes, Path], 
        content_type: str,
        detailed: bool = True,
        use_ensemble: bool = True
    ) -> DetectionResult:
        """
        Analyze content for authenticity across multiple detection models.
        
        Args:
            content: Content to analyze (text, file path, or binary data)
            content_type: Type of content ('text', 'image', 'audio', 'video')
            detailed: Whether to include detailed analysis
            use_ensemble: Whether to use ensemble voting
            
        Returns:
            DetectionResult with authenticity analysis
        """
        start_time = time.time()
        
        try:
            if content_type.lower() == 'text':
                result = await self._analyze_text(content, detailed, use_ensemble)
            elif content_type.lower() in ['image', 'img', 'jpg', 'png', 'jpeg']:
                result = await self._analyze_image(content, detailed, use_ensemble)
            elif content_type.lower() in ['audio', 'wav', 'mp3', 'flac']:
                result = await self._analyze_audio(content, detailed, use_ensemble)
            elif content_type.lower() in ['video', 'mp4', 'avi', 'mov']:
                result = await self._analyze_video(content, detailed, use_ensemble)
            else:
                raise ValueError(f"Unsupported content type: {content_type}")
            
            # Update statistics
            self._update_stats(content_type.lower(), result)
            self.total_analyses += 1
            
            logger.info(f"Content analysis completed: {content_type}, score: {result.authenticity_score:.3f}")
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing content: {str(e)}")
            raise
    
    async def _analyze_text(self, text: str, detailed: bool, use_ensemble: bool) -> DetectionResult:
        """Analyze text content for AI generation."""
        start_time = time.time()
        
        # Get results from text detector
        text_result = await self.text_detector.detect(text, detailed=detailed)
        
        analysis_time = time.time() - start_time
        
        return DetectionResult(
            content_type="text",
            authenticity_score=text_result["authenticity_score"],
            confidence=text_result["confidence"],
            analysis_time=analysis_time,
            detailed_analysis=text_result.get("detailed_analysis", {}),
            model_results=text_result.get("model_results", {}),
            metadata=text_result.get("metadata", {})
        )
    
    async def _analyze_image(self, image_path: Union[str, Path, bytes], detailed: bool, use_ensemble: bool) -> DetectionResult:
        """Analyze image content for AI generation/deepfakes."""
        start_time = time.time()
        
        # Get results from image detector
        image_result = await self.image_detector.detect(image_path, detailed=detailed)
        
        analysis_time = time.time() - start_time
        
        return DetectionResult(
            content_type="image",
            authenticity_score=image_result["authenticity_score"],
            confidence=image_result["confidence"],
            analysis_time=analysis_time,
            detailed_analysis=image_result.get("detailed_analysis", {}),
            model_results=image_result.get("model_results", {}),
            metadata=image_result.get("metadata", {})
        )
    
    async def _analyze_audio(self, audio_path: Union[str, Path, bytes], detailed: bool, use_ensemble: bool) -> DetectionResult:
        """Analyze audio content for AI generation."""
        start_time = time.time()
        
        # Get results from audio detector
        audio_result = await self.audio_detector.detect(audio_path, detailed=detailed)
        
        analysis_time = time.time() - start_time
        
        return DetectionResult(
            content_type="audio",
            authenticity_score=audio_result["authenticity_score"],
            confidence=audio_result["confidence"],
            analysis_time=analysis_time,
            detailed_analysis=audio_result.get("detailed_analysis", {}),
            model_results=audio_result.get("model_results", {}),
            metadata=audio_result.get("metadata", {})
        )
    
    async def _analyze_video(self, video_path: Union[str, Path, bytes], detailed: bool, use_ensemble: bool) -> DetectionResult:
        """Analyze video content for deepfakes (combines image and audio analysis)."""
        start_time = time.time()
        
        # For video, we'll extract frames and audio, then analyze both
        # This is a simplified implementation - in practice, you'd use specialized video analysis
        try:
            # Extract key frames for image analysis
            image_result = await self.image_detector.detect(video_path, detailed=detailed)
            
            # Extract audio for audio analysis
            audio_result = await self.audio_detector.detect(video_path, detailed=detailed)
            
            # Combine results (weighted average)
            combined_score = (image_result["authenticity_score"] * 0.7 + 
                            audio_result["authenticity_score"] * 0.3)
            combined_confidence = (image_result["confidence"] + audio_result["confidence"]) / 2
            
            analysis_time = time.time() - start_time
            
            return DetectionResult(
                content_type="video",
                authenticity_score=combined_score,
                confidence=combined_confidence,
                analysis_time=analysis_time,
                detailed_analysis={
                    "image_analysis": image_result.get("detailed_analysis", {}),
                    "audio_analysis": audio_result.get("detailed_analysis", {})
                },
                model_results={
                    "image_models": image_result.get("model_results", {}),
                    "audio_models": audio_result.get("model_results", {})
                },
                metadata={
                    "video_metadata": {},
                    "processing_notes": "Combined image and audio analysis"
                }
            )
            
        except Exception as e:
            logger.error(f"Error analyzing video: {str(e)}")
            # Fallback to image-only analysis
            image_result = await self.image_detector.detect(video_path, detailed=detailed)
            analysis_time = time.time() - start_time
            
            return DetectionResult(
                content_type="video",
                authenticity_score=image_result["authenticity_score"],
                confidence=image_result["confidence"] * 0.8,  # Reduce confidence for fallback
                analysis_time=analysis_time,
                detailed_analysis=image_result.get("detailed_analysis", {}),
                model_results=image_result.get("model_results", {}),
                metadata={"processing_notes": "Video analyzed as image sequence only"}
            )
    
    async def batch_analyze(
        self, 
        items: List[Dict[str, Any]], 
        max_concurrent: int = 5
    ) -> List[DetectionResult]:
        """
        Analyze multiple content items in parallel.
        
        Args:
            items: List of items with 'content', 'type' keys
            max_concurrent: Maximum concurrent analyses
            
        Returns:
            List of DetectionResult objects
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def analyze_item(item):
            async with semaphore:
                return await self.analyze_content(
                    content=item["content"],
                    content_type=item["type"],
                    detailed=item.get("detailed", True),
                    use_ensemble=item.get("use_ensemble", True)
                )
        
        tasks = [analyze_item(item) for item in items]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing item {i}: {str(result)}")
                # Create error result
                processed_results.append(DetectionResult(
                    content_type=items[i]["type"],
                    authenticity_score=0.5,  # Neutral score for errors
                    confidence=0.0,
                    analysis_time=0.0,
                    detailed_analysis={"error": str(result)},
                    model_results={},
                    metadata={"status": "error"}
                ))
            else:
                processed_results.append(result)
        
        return processed_results
    
    def _update_stats(self, content_type: str, result: DetectionResult):
        """Update detection statistics."""
        if content_type in self.detection_stats:
            stats = self.detection_stats[content_type]
            count = stats["count"]
            
            # Update running averages
            stats["avg_score"] = (stats["avg_score"] * count + result.authenticity_score) / (count + 1)
            stats["avg_time"] = (stats["avg_time"] * count + result.analysis_time) / (count + 1)
            stats["count"] += 1
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get detection statistics."""
        return {
            "total_analyses": self.total_analyses,
            "by_type": self.detection_stats.copy(),
            "overall_avg_score": sum(s["avg_score"] * s["count"] for s in self.detection_stats.values()) / max(self.total_analyses, 1)
        }
    
    def export_results(self, results: List[DetectionResult], format: str = "json") -> str:
        """
        Export detection results in specified format.
        
        Args:
            results: List of DetectionResult objects
            format: Export format ('json', 'csv', 'html')
            
        Returns:
            Formatted string of results
        """
        if format.lower() == "json":
            return json.dumps([
                {
                    "content_type": r.content_type,
                    "authenticity_score": r.authenticity_score,
                    "confidence": r.confidence,
                    "risk_level": r.risk_level,
                    "analysis_time": r.analysis_time,
                    "is_authentic": r.is_authentic,
                    "detailed_analysis": r.detailed_analysis,
                    "model_results": r.model_results,
                    "metadata": r.metadata
                } for r in results
            ], indent=2)
        
        elif format.lower() == "csv":
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Header
            writer.writerow([
                "Content Type", "Authenticity Score", "Confidence", 
                "Risk Level", "Analysis Time", "Is Authentic"
            ])
            
            # Data
            for r in results:
                writer.writerow([
                    r.content_type, f"{r.authenticity_score:.3f}", f"{r.confidence:.3f}",
                    r.risk_level, f"{r.analysis_time:.3f}", r.is_authentic
                ])
            
            return output.getvalue()
        
        else:
            raise ValueError(f"Unsupported export format: {format}")


# Convenience functions
async def quick_text_check(text: str) -> float:
    """Quick text authenticity check. Returns authenticity score (0-1)."""
    detector = AuthenticityDetector()
    result = await detector.analyze_content(text, "text", detailed=False)
    return result.authenticity_score


async def quick_image_check(image_path: str) -> float:
    """Quick image authenticity check. Returns authenticity score (0-1)."""
    detector = AuthenticityDetector()
    result = await detector.analyze_content(image_path, "image", detailed=False)
    return result.authenticity_score
