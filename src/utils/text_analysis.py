"""Text analysis utilities for linguistic feature extraction."""

import re
import string
from typing import Dict, List, Any
import numpy as np
from collections import Counter


class TextAnalyzer:
    """Utility class for extracting linguistic features from text."""
    
    def __init__(self):
        """Initialize the text analyzer."""
        self.personal_pronouns = {
            'i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves',
            'you', 'your', 'yours', 'yourself', 'yourselves'
        }
        
        self.informal_words = {
            'gonna', 'wanna', 'gotta', 'yeah', 'yep', 'nope', 'ok', 'okay', 
            'hmm', 'uh', 'um', 'wow', 'cool', 'awesome', 'lol', 'omg'
        }
    
    def extract_features(self, text: str) -> Dict[str, Any]:
        """Extract comprehensive linguistic features from text."""
        
        # Basic preprocessing
        words = self._tokenize_words(text)
        sentences = self._tokenize_sentences(text)
        
        # Calculate features
        features = {
            # Basic statistics
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len(sentences),
            'paragraph_count': len([p for p in text.split('\n\n') if p.strip()]),
            
            # Length metrics
            'avg_word_length': np.mean([len(word) for word in words]) if words else 0,
            'avg_sentence_length': np.mean([len(sent.split()) for sent in sentences if sent.strip()]) if sentences else 0,
            'sentence_length_variance': np.var([len(sent.split()) for sent in sentences if sent.strip()]) if sentences else 0,
            
            # Vocabulary metrics
            'vocabulary_diversity': self._calculate_vocabulary_diversity(words),
            'hapax_legomena_ratio': self._calculate_hapax_ratio(words),
            
            # Punctuation metrics
            'punctuation_density': self._calculate_punctuation_density(text),
            'exclamation_ratio': text.count('!') / len(text) if text else 0,
            'question_ratio': text.count('?') / len(text) if text else 0,
            
            # Style metrics
            'personal_pronouns': self._calculate_personal_pronoun_ratio(words),
            'informal_language': self._calculate_informal_ratio(words),
            'capitalization_ratio': self._calculate_capitalization_ratio(words),
            
            # Complexity metrics
            'repetitive_phrases': self._count_repetitive_phrases(text),
            'sentence_complexity': self._calculate_sentence_complexity(sentences),
            'lexical_density': self._calculate_lexical_density(words),
            
            # AI-specific patterns
            'transition_word_density': self._calculate_transition_density(words),
            'passive_voice_ratio': self._estimate_passive_voice(text),
            'modal_verb_ratio': self._calculate_modal_verb_ratio(words)
        }
        
        return features
    
    def _tokenize_words(self, text: str) -> List[str]:
        """Tokenize text into words."""
        # Remove punctuation and convert to lowercase
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return [word for word in text.split() if word]
    
    def _tokenize_sentences(self, text: str) -> List[str]:
        """Tokenize text into sentences."""
        # Split on sentence-ending punctuation
        sentences = re.split(r'[.!?]+', text)
        return [sent.strip() for sent in sentences if sent.strip()]
    
    def _calculate_vocabulary_diversity(self, words: List[str]) -> float:
        """Calculate vocabulary diversity (unique words / total words)."""
        if not words:
            return 0.0
        return len(set(words)) / len(words)
    
    def _calculate_hapax_ratio(self, words: List[str]) -> float:
        """Calculate ratio of words that appear only once."""
        if not words:
            return 0.0
        word_counts = Counter(words)
        hapax_count = sum(1 for count in word_counts.values() if count == 1)
        return hapax_count / len(words)
    
    def _calculate_punctuation_density(self, text: str) -> float:
        """Calculate density of punctuation marks."""
        if not text:
            return 0.0
        punct_count = sum(1 for char in text if char in string.punctuation)
        return punct_count / len(text)
    
    def _calculate_personal_pronoun_ratio(self, words: List[str]) -> float:
        """Calculate ratio of personal pronouns."""
        if not words:
            return 0.0
        pronoun_count = sum(1 for word in words if word in self.personal_pronouns)
        return pronoun_count / len(words)
    
    def _calculate_informal_ratio(self, words: List[str]) -> float:
        """Calculate ratio of informal language."""
        if not words:
            return 0.0
        informal_count = sum(1 for word in words if word in self.informal_words)
        return informal_count / len(words)
    
    def _calculate_capitalization_ratio(self, words: List[str]) -> float:
        """Calculate ratio of capitalized words (excluding sentence starts)."""
        if not words:
            return 0.0
        # This is a simplified approach - in practice, you'd need more sophisticated sentence boundary detection
        cap_count = sum(1 for word in words if word[0].isupper() and len(word) > 1)
        return cap_count / len(words)
    
    def _count_repetitive_phrases(self, text: str) -> int:
        """Count repetitive phrases (simplified heuristic)."""
        # Look for repeated 3-grams
        words = text.lower().split()
        if len(words) < 3:
            return 0
        
        trigrams = []
        for i in range(len(words) - 2):
            trigram = ' '.join(words[i:i+3])
            trigrams.append(trigram)
        
        trigram_counts = Counter(trigrams)
        return sum(1 for count in trigram_counts.values() if count > 1)
    
    def _calculate_sentence_complexity(self, sentences: List[str]) -> float:
        """Calculate average sentence complexity (simplified)."""
        if not sentences:
            return 0.0
        
        complexities = []
        for sentence in sentences:
            words = sentence.split()
            # Simple complexity measure: number of clauses (approximated by conjunctions)
            conjunctions = ['and', 'but', 'or', 'because', 'since', 'while', 'although', 'however']
            conjunction_count = sum(1 for word in words if word.lower() in conjunctions)
            complexity = 1 + conjunction_count  # At least 1 clause per sentence
            complexities.append(complexity)
        
        return np.mean(complexities)
    
    def _calculate_lexical_density(self, words: List[str]) -> float:
        """Calculate lexical density (content words / total words)."""
        if not words:
            return 0.0
        
        # Function words (simplified list)
        function_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'must', 'shall'
        }
        
        content_words = sum(1 for word in words if word not in function_words)
        return content_words / len(words)
    
    def _calculate_transition_density(self, words: List[str]) -> float:
        """Calculate density of transition words (common in AI text)."""
        if not words:
            return 0.0
        
        transition_words = {
            'however', 'therefore', 'furthermore', 'moreover', 'additionally',
            'consequently', 'nevertheless', 'nonetheless', 'meanwhile',
            'subsequently', 'accordingly', 'thus', 'hence', 'indeed'
        }
        
        transition_count = sum(1 for word in words if word in transition_words)
        return transition_count / len(words)
    
    def _estimate_passive_voice(self, text: str) -> float:
        """Estimate passive voice usage (simplified heuristic)."""
        if not text:
            return 0.0
        
        # Look for patterns like "was/were + past participle"
        passive_patterns = [
            r'\b(was|were|is|are|been|being)\s+\w+ed\b',
            r'\b(was|were|is|are|been|being)\s+\w+en\b'
        ]
        
        passive_count = 0
        for pattern in passive_patterns:
            passive_count += len(re.findall(pattern, text, re.IGNORECASE))
        
        sentences = self._tokenize_sentences(text)
        return passive_count / max(len(sentences), 1)
    
    def _calculate_modal_verb_ratio(self, words: List[str]) -> float:
        """Calculate ratio of modal verbs."""
        if not words:
            return 0.0
        
        modal_verbs = {
            'can', 'could', 'may', 'might', 'will', 'would', 'shall', 'should',
            'must', 'ought', 'need', 'dare'
        }
        
        modal_count = sum(1 for word in words if word in modal_verbs)
        return modal_count / len(words)
