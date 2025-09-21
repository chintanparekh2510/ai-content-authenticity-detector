"""
Text Authenticity Detector using multiple AI models including GPT-5.
Combines statistical analysis, linguistic patterns, and AI-powered detection.
"""

import os
import re
import asyncio
import statistics
from typing import Dict, List, Optional, Any, Tuple
import logging
import time
import math

import openai
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils.config import Config
from .utils.logger import setup_logger
from .utils.text_analysis import TextAnalyzer

logger = setup_logger(__name__)


class TextAuthenticityDetector:
    """
    Advanced text authenticity detection using ensemble of models and techniques.
    """
    
    def __init__(self, config: Config):
        """Initialize the text authenticity detector."""
        self.config = config
        self.openai_client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Initialize models
        self._init_models()
        
        # Text analyzer for linguistic features
        self.text_analyzer = TextAnalyzer()
        
        logger.info("Text Authenticity Detector initialized")
    
    def _init_models(self):
        """Initialize detection models."""
        try:
            # Perplexity-based detector (using a language model)
            self.perplexity_tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.perplexity_model = AutoModelForSequenceClassification.from_pretrained("gpt2")
            
            # Sentence transformer for semantic analysis
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # AI text classifier (using RoBERTa-based detector)
            try:
                self.ai_classifier = pipeline(
                    "text-classification",
                    model="Hello-SimpleAI/chatgpt-detector-roberta",
                    tokenizer="Hello-SimpleAI/chatgpt-detector-roberta"
                )
            except Exception as e:
                logger.warning(f"Could not load AI classifier: {e}")
                self.ai_classifier = None
            
            # TF-IDF vectorizer for pattern analysis
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 3),
                stop_words='english'
            )
            
            logger.info("Text detection models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise
    
    async def detect(self, text: str, detailed: bool = True) -> Dict[str, Any]:
        """
        Detect if text is AI-generated using ensemble approach.
        
        Args:
            text: Text content to analyze
            detailed: Whether to include detailed analysis
            
        Returns:
            Dictionary with detection results
        """
        if not text or len(text.strip()) < 10:
            return {
                "authenticity_score": 0.5,
                "confidence": 0.0,
                "error": "Text too short for reliable analysis"
            }
        
        start_time = time.time()
        
        try:
            # Run multiple detection methods
            detection_results = {}
            
            # 1. GPT-5 Analysis (primary detector)
            gpt5_result = await self._gpt5_analysis(text)
            detection_results["gpt5"] = gpt5_result
            
            # 2. Perplexity Analysis
            perplexity_result = await self._perplexity_analysis(text)
            detection_results["perplexity"] = perplexity_result
            
            # 3. Linguistic Pattern Analysis
            linguistic_result = await self._linguistic_analysis(text)
            detection_results["linguistic"] = linguistic_result
            
            # 4. AI Classifier (if available)
            if self.ai_classifier:
                classifier_result = await self._classifier_analysis(text)
                detection_results["classifier"] = classifier_result
            
            # 5. Statistical Analysis
            statistical_result = await self._statistical_analysis(text)
            detection_results["statistical"] = statistical_result
            
            # Ensemble voting
            authenticity_score = self._ensemble_voting(detection_results)
            confidence = self._calculate_confidence(detection_results)
            
            analysis_time = time.time() - start_time
            
            result = {
                "authenticity_score": authenticity_score,
                "confidence": confidence,
                "model_results": detection_results,
                "metadata": {
                    "text_length": len(text),
                    "word_count": len(text.split()),
                    "analysis_time": analysis_time
                }
            }
            
            if detailed:
                result["detailed_analysis"] = await self._detailed_analysis(text, detection_results)
            
            return result
            
        except Exception as e:
            logger.error(f"Error in text detection: {str(e)}")
            return {
                "authenticity_score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _gpt5_analysis(self, text: str) -> Dict[str, Any]:
        """Analyze text using GPT-5 (or GPT-4 if GPT-5 not available)."""
        try:
            prompt = f"""
            Analyze the following text to determine if it was generated by AI or written by a human.
            Consider factors like:
            1. Writing style and flow
            2. Repetitive patterns common in AI text
            3. Vocabulary usage and complexity
            4. Logical consistency and creativity
            5. Subtle linguistic markers
            
            Text to analyze:
            "{text[:2000]}"  # Limit text length for API efficiency
            
            Provide your analysis in the following JSON format:
            {{
                "authenticity_score": <float between 0.0 and 1.0, where 1.0 = definitely human, 0.0 = definitely AI>,
                "confidence": <float between 0.0 and 1.0>,
                "reasoning": "<brief explanation>",
                "ai_indicators": ["<list of AI-like patterns found>"],
                "human_indicators": ["<list of human-like patterns found>"]
            }}
            """
            
            response = await self.openai_client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            
            # Parse JSON response
            import json
            result_text = response.choices[0].message.content
            
            # Extract JSON from response (handle cases where GPT includes extra text)
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return {
                    "score": result.get("authenticity_score", 0.5),
                    "confidence": result.get("confidence", 0.7),
                    "reasoning": result.get("reasoning", ""),
                    "ai_indicators": result.get("ai_indicators", []),
                    "human_indicators": result.get("human_indicators", [])
                }
            else:
                # Fallback parsing
                return {
                    "score": 0.5,
                    "confidence": 0.3,
                    "reasoning": "Could not parse GPT response",
                    "raw_response": result_text
                }
                
        except Exception as e:
            logger.error(f"GPT-5 analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _perplexity_analysis(self, text: str) -> Dict[str, Any]:
        """Analyze text perplexity to detect AI generation."""
        try:
            # Tokenize text
            tokens = self.perplexity_tokenizer.encode(text, return_tensors='pt', max_length=512, truncation=True)
            
            # Calculate perplexity (simplified approach)
            with torch.no_grad():
                outputs = self.perplexity_model(tokens, labels=tokens)
                loss = outputs.loss
                perplexity = math.exp(loss.item())
            
            # AI-generated text typically has lower perplexity
            # Normalize to 0-1 scale (higher = more human-like)
            normalized_score = min(1.0, max(0.0, (perplexity - 10) / 90))  # Rough normalization
            
            return {
                "score": normalized_score,
                "confidence": 0.6,
                "perplexity": perplexity,
                "reasoning": f"Perplexity: {perplexity:.2f} - {'Higher' if normalized_score > 0.5 else 'Lower'} than typical AI text"
            }
            
        except Exception as e:
            logger.error(f"Perplexity analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _linguistic_analysis(self, text: str) -> Dict[str, Any]:
        """Analyze linguistic patterns to detect AI generation."""
        try:
            features = self.text_analyzer.extract_features(text)
            
            # AI detection heuristics based on linguistic patterns
            ai_indicators = []
            human_indicators = []
            
            # Check for AI-typical patterns
            if features.get("avg_sentence_length", 0) > 25:
                ai_indicators.append("Very long average sentence length")
            
            if features.get("vocabulary_diversity", 0) < 0.4:
                ai_indicators.append("Low vocabulary diversity")
            
            if features.get("repetitive_phrases", 0) > 3:
                ai_indicators.append("High phrase repetition")
            
            # Check for human-typical patterns
            if features.get("sentence_length_variance", 0) > 100:
                human_indicators.append("High sentence length variation")
            
            if features.get("informal_language", 0) > 0.1:
                human_indicators.append("Informal language usage")
            
            if features.get("personal_pronouns", 0) > 0.05:
                human_indicators.append("Frequent personal pronoun usage")
            
            # Calculate score based on indicators
            ai_score = len(ai_indicators) * 0.2
            human_score = len(human_indicators) * 0.2
            base_score = 0.5
            
            authenticity_score = max(0.0, min(1.0, base_score + human_score - ai_score))
            
            return {
                "score": authenticity_score,
                "confidence": 0.5,
                "ai_indicators": ai_indicators,
                "human_indicators": human_indicators,
                "linguistic_features": features
            }
            
        except Exception as e:
            logger.error(f"Linguistic analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _classifier_analysis(self, text: str) -> Dict[str, Any]:
        """Use pre-trained AI text classifier."""
        try:
            # Truncate text if too long
            if len(text) > 2000:
                text = text[:2000]
            
            result = self.ai_classifier(text)
            
            # Convert to our scoring system (assuming classifier outputs HUMAN/AI labels)
            if isinstance(result, list) and len(result) > 0:
                prediction = result[0]
                label = prediction.get('label', '').upper()
                score = prediction.get('score', 0.5)
                
                if 'HUMAN' in label:
                    authenticity_score = score
                elif 'AI' in label or 'GPT' in label:
                    authenticity_score = 1.0 - score
                else:
                    authenticity_score = 0.5
                
                return {
                    "score": authenticity_score,
                    "confidence": score,
                    "label": label,
                    "raw_prediction": prediction
                }
            else:
                return {
                    "score": 0.5,
                    "confidence": 0.0,
                    "error": "Invalid classifier output"
                }
                
        except Exception as e:
            logger.error(f"Classifier analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    async def _statistical_analysis(self, text: str) -> Dict[str, Any]:
        """Statistical analysis of text patterns."""
        try:
            # Basic statistical features
            words = text.split()
            sentences = re.split(r'[.!?]+', text)
            
            # Calculate features
            avg_word_length = np.mean([len(word) for word in words]) if words else 0
            avg_sentence_length = np.mean([len(sent.split()) for sent in sentences if sent.strip()]) if sentences else 0
            
            # Punctuation analysis
            punctuation_density = len(re.findall(r'[.!?,:;]', text)) / len(text) if text else 0
            
            # Repetition analysis
            word_freq = {}
            for word in words:
                word_freq[word.lower()] = word_freq.get(word.lower(), 0) + 1
            
            repetition_score = sum(1 for freq in word_freq.values() if freq > 2) / len(word_freq) if word_freq else 0
            
            # AI detection heuristics
            features = {
                "avg_word_length": avg_word_length,
                "avg_sentence_length": avg_sentence_length,
                "punctuation_density": punctuation_density,
                "repetition_score": repetition_score
            }
            
            # Simple scoring based on statistical patterns
            score = 0.5
            
            # AI text often has more consistent patterns
            if 4 < avg_word_length < 6 and 15 < avg_sentence_length < 25:
                score -= 0.2  # More AI-like
            
            if repetition_score > 0.1:
                score -= 0.15  # High repetition suggests AI
            
            if punctuation_density < 0.02:
                score -= 0.1  # AI often uses less varied punctuation
            
            score = max(0.0, min(1.0, score))
            
            return {
                "score": score,
                "confidence": 0.4,
                "features": features,
                "reasoning": "Statistical pattern analysis"
            }
            
        except Exception as e:
            logger.error(f"Statistical analysis error: {str(e)}")
            return {
                "score": 0.5,
                "confidence": 0.0,
                "error": str(e)
            }
    
    def _ensemble_voting(self, detection_results: Dict[str, Dict[str, Any]]) -> float:
        """Combine results from multiple detectors using weighted voting."""
        weights = {
            "gpt5": 0.4,      # Highest weight for GPT-5 analysis
            "classifier": 0.25,  # Pre-trained classifier
            "perplexity": 0.15,  # Perplexity analysis
            "linguistic": 0.15,  # Linguistic patterns
            "statistical": 0.05  # Statistical analysis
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
        agreement_factor = max(0, 1 - score_variance * 2)  # Normalize variance impact
        
        # Average confidence of individual detectors
        avg_confidence = np.mean(confidences)
        
        # Combine agreement and individual confidences
        overall_confidence = (agreement_factor * 0.6 + avg_confidence * 0.4)
        
        return min(1.0, max(0.0, overall_confidence))
    
    async def _detailed_analysis(self, text: str, detection_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Generate detailed analysis report."""
        
        # Collect all indicators
        all_ai_indicators = []
        all_human_indicators = []
        
        for detector, result in detection_results.items():
            ai_indicators = result.get("ai_indicators", [])
            human_indicators = result.get("human_indicators", [])
            
            all_ai_indicators.extend([f"{detector}: {indicator}" for indicator in ai_indicators])
            all_human_indicators.extend([f"{detector}: {indicator}" for indicator in human_indicators])
        
        # Text statistics
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        
        return {
            "text_statistics": {
                "character_count": len(text),
                "word_count": len(words),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "avg_word_length": np.mean([len(word) for word in words]) if words else 0,
                "avg_sentence_length": np.mean([len(sent.split()) for sent in sentences if sent.strip()]) if sentences else 0
            },
            "ai_indicators": all_ai_indicators,
            "human_indicators": all_human_indicators,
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
            return "Content appears to be human-written with high confidence."
        elif avg_score >= 0.6:
            return "Content likely human-written, but some AI-like patterns detected."
        elif avg_score >= 0.4:
            return "Content authenticity uncertain - mixed indicators present."
        elif avg_score >= 0.2:
            return "Content likely AI-generated with some human-like elements."
        else:
            return "Content appears to be AI-generated with high confidence."
