// Content script for AI Content Authenticity Detector browser extension

class ContentDetector {
    constructor() {
        this.apiUrl = 'http://localhost:8000/api/v1';
        this.settings = {
            autoDetect: true,
            showConfidence: true,
            highlightSuspicious: true,
            threshold: 0.7
        };
        
        this.analyzedElements = new Set();
        this.analysisResults = new Map();
        this.isAnalyzing = false;
        
        this.init();
    }
    
    async init() {
        await this.loadSettings();
        this.setupMessageListener();
        
        if (this.settings.autoDetect) {
            this.startAutoDetection();
        }
        
        console.log('AI Content Authenticity Detector initialized');
    }
    
    async loadSettings() {
        try {
            const result = await chrome.storage.sync.get(['detectorSettings']);
            if (result.detectorSettings) {
                this.settings = { ...this.settings, ...result.detectorSettings };
            }
        } catch (error) {
            console.error('Error loading settings:', error);
        }
    }
    
    setupMessageListener() {
        chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
            switch (request.action) {
                case 'analyzePage':
                    this.analyzePage().then(results => {
                        sendResponse({ success: true, results });
                    }).catch(error => {
                        sendResponse({ success: false, error: error.message });
                    });
                    return true; // Keep message channel open for async response
                
                case 'getPageStatus':
                    sendResponse({ status: this.getPageStatus() });
                    break;
                
                case 'settingChanged':
                    this.settings[request.setting] = request.value;
                    this.handleSettingChange(request.setting, request.value);
                    break;
                
                default:
                    console.warn('Unknown message action:', request.action);
            }
        });
    }
    
    handleSettingChange(setting, value) {
        switch (setting) {
            case 'autoDetect':
                if (value) {
                    this.startAutoDetection();
                } else {
                    this.stopAutoDetection();
                }
                break;
            
            case 'highlightSuspicious':
                if (value) {
                    this.showAllHighlights();
                } else {
                    this.hideAllHighlights();
                }
                break;
            
            case 'showConfidence':
                this.updateAllTooltips();
                break;
        }
    }
    
    startAutoDetection() {
        // Monitor for new content
        this.observer = new MutationObserver((mutations) => {
            if (this.isAnalyzing) return;
            
            let hasNewContent = false;
            mutations.forEach(mutation => {
                if (mutation.type === 'childList' && mutation.addedNodes.length > 0) {
                    hasNewContent = true;
                }
            });
            
            if (hasNewContent) {
                // Debounce auto-detection
                clearTimeout(this.autoDetectTimeout);
                this.autoDetectTimeout = setTimeout(() => {
                    this.analyzeNewContent();
                }, 1000);
            }
        });
        
        this.observer.observe(document.body, {
            childList: true,
            subtree: true
        });
    }
    
    stopAutoDetection() {
        if (this.observer) {
            this.observer.disconnect();
            this.observer = null;
        }
        
        if (this.autoDetectTimeout) {
            clearTimeout(this.autoDetectTimeout);
        }
    }
    
    async analyzePage() {
        if (this.isAnalyzing) {
            throw new Error('Analysis already in progress');
        }
        
        this.isAnalyzing = true;
        
        try {
            const textElements = this.extractTextElements();
            const results = [];
            
            for (const element of textElements) {
                const text = element.textContent.trim();
                
                if (text.length < 50) continue; // Skip very short text
                if (this.analyzedElements.has(element)) continue; // Skip already analyzed
                
                try {
                    const result = await this.analyzeText(text);
                    result.element = element;
                    results.push(result);
                    
                    this.analyzedElements.add(element);
                    this.analysisResults.set(element, result);
                    
                    // Apply highlighting if enabled
                    if (this.settings.highlightSuspicious) {
                        this.highlightElement(element, result);
                    }
                    
                    // Add tooltip if enabled
                    if (this.settings.showConfidence) {
                        this.addTooltip(element, result);
                    }
                    
                } catch (error) {
                    console.error('Error analyzing element:', error);
                }
            }
            
            return results;
            
        } finally {
            this.isAnalyzing = false;
        }
    }
    
    async analyzeNewContent() {
        if (this.isAnalyzing) return;
        
        try {
            await this.analyzePage();
        } catch (error) {
            console.error('Error in auto-detection:', error);
        }
    }
    
    extractTextElements() {
        const elements = [];
        const selectors = [
            'p', 'div', 'article', 'section', 'main',
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'blockquote', 'li', 'td', 'th',
            '[role="article"]', '[role="main"]'
        ];
        
        selectors.forEach(selector => {
            const found = document.querySelectorAll(selector);
            found.forEach(element => {
                const text = element.textContent.trim();
                if (text.length >= 50 && this.isVisibleElement(element)) {
                    elements.push(element);
                }
            });
        });
        
        // Remove duplicates and nested elements
        return this.filterElements(elements);
    }
    
    filterElements(elements) {
        const filtered = [];
        
        for (const element of elements) {
            let isNested = false;
            
            for (const other of elements) {
                if (other !== element && other.contains(element)) {
                    isNested = true;
                    break;
                }
            }
            
            if (!isNested) {
                filtered.push(element);
            }
        }
        
        return filtered;
    }
    
    isVisibleElement(element) {
        const rect = element.getBoundingClientRect();
        const style = window.getComputedStyle(element);
        
        return (
            rect.width > 0 &&
            rect.height > 0 &&
            style.display !== 'none' &&
            style.visibility !== 'hidden' &&
            style.opacity !== '0'
        );
    }
    
    async analyzeText(text) {
        try {
            const response = await fetch(`${this.apiUrl}/analyze/text`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    content: text,
                    detailed: false,
                    use_ensemble: true
                })
            });
            
            if (!response.ok) {
                throw new Error(`API request failed: ${response.status}`);
            }
            
            const result = await response.json();
            return result;
            
        } catch (error) {
            console.error('Error calling API:', error);
            // Return neutral result on error
            return {
                authenticity_score: 0.5,
                confidence: 0.0,
                risk_level: 'UNKNOWN',
                is_authentic: true,
                analysis_time: 0,
                error: error.message
            };
        }
    }
    
    highlightElement(element, result) {
        // Remove existing highlight
        element.classList.remove('ai-detector-highlight-suspicious', 'ai-detector-highlight-authentic');
        
        if (result.authenticity_score < this.settings.threshold) {
            element.classList.add('ai-detector-highlight-suspicious');
        } else if (result.authenticity_score > 0.8) {
            element.classList.add('ai-detector-highlight-authentic');
        }
    }
    
    addTooltip(element, result) {
        // Remove existing tooltip
        const existingTooltip = element.querySelector('.ai-detector-tooltip');
        if (existingTooltip) {
            existingTooltip.remove();
        }
        
        const tooltip = document.createElement('div');
        tooltip.className = 'ai-detector-tooltip';
        tooltip.innerHTML = this.generateTooltipContent(result);
        
        element.style.position = 'relative';
        element.appendChild(tooltip);
    }
    
    generateTooltipContent(result) {
        const score = (result.authenticity_score * 100).toFixed(1);
        const confidence = (result.confidence * 100).toFixed(1);
        
        let statusIcon = '✅';
        let statusText = 'Authentic';
        
        if (result.authenticity_score < 0.4) {
            statusIcon = '❌';
            statusText = 'AI-Generated';
        } else if (result.authenticity_score < this.settings.threshold) {
            statusIcon = '⚠️';
            statusText = 'Suspicious';
        }
        
        return `
            <div class="tooltip-header">
                <span class="tooltip-icon">${statusIcon}</span>
                <span class="tooltip-title">${statusText}</span>
            </div>
            <div class="tooltip-content">
                <div class="tooltip-metric">
                    <span class="tooltip-label">Authenticity:</span>
                    <span class="tooltip-value">${score}%</span>
                </div>
                <div class="tooltip-metric">
                    <span class="tooltip-label">Confidence:</span>
                    <span class="tooltip-value">${confidence}%</span>
                </div>
                <div class="tooltip-metric">
                    <span class="tooltip-label">Risk:</span>
                    <span class="tooltip-value">${result.risk_level}</span>
                </div>
            </div>
        `;
    }
    
    showAllHighlights() {
        this.analysisResults.forEach((result, element) => {
            this.highlightElement(element, result);
        });
    }
    
    hideAllHighlights() {
        document.querySelectorAll('.ai-detector-highlight-suspicious, .ai-detector-highlight-authentic')
                .forEach(element => {
                    element.classList.remove('ai-detector-highlight-suspicious', 'ai-detector-highlight-authentic');
                });
    }
    
    updateAllTooltips() {
        this.analysisResults.forEach((result, element) => {
            if (this.settings.showConfidence) {
                this.addTooltip(element, result);
            } else {
                const tooltip = element.querySelector('.ai-detector-tooltip');
                if (tooltip) {
                    tooltip.remove();
                }
            }
        });
    }
    
    getPageStatus() {
        const totalAnalyzed = this.analysisResults.size;
        
        if (totalAnalyzed === 0) {
            return {
                icon: '📄',
                text: 'Page ready',
                detail: 'Click analyze to start detection'
            };
        }
        
        const suspiciousCount = Array.from(this.analysisResults.values())
                                     .filter(r => r.authenticity_score < this.settings.threshold).length;
        
        if (suspiciousCount === 0) {
            return {
                icon: '✅',
                text: 'All content authentic',
                detail: `${totalAnalyzed} elements analyzed`
            };
        } else {
            return {
                icon: '⚠️',
                text: 'Suspicious content found',
                detail: `${suspiciousCount}/${totalAnalyzed} elements flagged`
            };
        }
    }
}

// Initialize content detector when page loads
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        new ContentDetector();
    });
} else {
    new ContentDetector();
}
