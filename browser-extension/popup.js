// Popup script for AI Content Authenticity Detector browser extension

class PopupController {
    constructor() {
        this.apiUrl = 'http://localhost:8000/api/v1';
        this.settings = {
            autoDetect: true,
            showConfidence: true,
            highlightSuspicious: true,
            threshold: 0.7
        };
        
        this.stats = {
            totalAnalyzed: 0,
            suspiciousFound: 0,
            totalScore: 0,
            totalTime: 0
        };
        
        this.init();
    }
    
    async init() {
        await this.loadSettings();
        await this.loadStats();
        this.setupEventListeners();
        this.updateUI();
        this.checkPageStatus();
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
    
    async saveSettings() {
        try {
            await chrome.storage.sync.set({ detectorSettings: this.settings });
        } catch (error) {
            console.error('Error saving settings:', error);
        }
    }
    
    async loadStats() {
        try {
            const result = await chrome.storage.local.get(['detectorStats']);
            if (result.detectorStats) {
                this.stats = { ...this.stats, ...result.detectorStats };
            }
        } catch (error) {
            console.error('Error loading stats:', error);
        }
    }
    
    async saveStats() {
        try {
            await chrome.storage.local.set({ detectorStats: this.stats });
        } catch (error) {
            console.error('Error saving stats:', error);
        }
    }
    
    setupEventListeners() {
        // Toggle switches
        document.getElementById('autoDetectToggle').addEventListener('click', () => {
            this.toggleSetting('autoDetect');
        });
        
        document.getElementById('showConfidenceToggle').addEventListener('click', () => {
            this.toggleSetting('showConfidence');
        });
        
        document.getElementById('highlightToggle').addEventListener('click', () => {
            this.toggleSetting('highlightSuspicious');
        });
        
        // Buttons
        document.getElementById('analyzeButton').addEventListener('click', () => {
            this.analyzeCurrentPage();
        });
        
        document.getElementById('settingsButton').addEventListener('click', () => {
            this.openSettings();
        });
    }
    
    toggleSetting(settingName) {
        this.settings[settingName] = !this.settings[settingName];
        this.saveSettings();
        this.updateUI();
        
        // Send message to content script about setting change
        this.sendMessageToTab({
            action: 'settingChanged',
            setting: settingName,
            value: this.settings[settingName]
        });
    }
    
    updateUI() {
        // Update toggle switches
        this.updateToggle('autoDetectToggle', this.settings.autoDetect);
        this.updateToggle('showConfidenceToggle', this.settings.showConfidence);
        this.updateToggle('highlightToggle', this.settings.highlightSuspicious);
        
        // Update statistics
        document.getElementById('totalAnalyzed').textContent = this.stats.totalAnalyzed;
        document.getElementById('suspiciousFound').textContent = this.stats.suspiciousFound;
        
        const avgScore = this.stats.totalAnalyzed > 0 ? 
            (this.stats.totalScore / this.stats.totalAnalyzed).toFixed(2) : '0.0';
        document.getElementById('avgScore').textContent = avgScore;
        
        const avgTime = this.stats.totalAnalyzed > 0 ? 
            (this.stats.totalTime / this.stats.totalAnalyzed).toFixed(1) + 's' : '0.0s';
        document.getElementById('avgTime').textContent = avgTime;
    }
    
    updateToggle(toggleId, isActive) {
        const toggle = document.getElementById(toggleId);
        if (isActive) {
            toggle.classList.add('active');
        } else {
            toggle.classList.remove('active');
        }
    }
    
    async checkPageStatus() {
        try {
            const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
            if (tabs.length === 0) return;
            
            // Send message to content script to get page status
            const response = await chrome.tabs.sendMessage(tabs[0].id, {
                action: 'getPageStatus'
            });
            
            if (response && response.status) {
                this.updateStatus(response.status);
            }
        } catch (error) {
            console.error('Error checking page status:', error);
            this.updateStatus({
                icon: '❓',
                text: 'Unable to connect',
                detail: 'Content script not loaded'
            });
        }
    }
    
    async analyzeCurrentPage() {
        this.showLoading(true);
        this.showMessage('', 'clear');
        
        try {
            const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
            if (tabs.length === 0) {
                throw new Error('No active tab found');
            }
            
            // Send analyze message to content script
            const response = await chrome.tabs.sendMessage(tabs[0].id, {
                action: 'analyzePage'
            });
            
            if (response && response.success) {
                this.handleAnalysisResult(response.results);
                this.showMessage('Analysis completed successfully!', 'success');
            } else {
                throw new Error(response?.error || 'Analysis failed');
            }
        } catch (error) {
            console.error('Analysis error:', error);
            this.showMessage(`Analysis failed: ${error.message}`, 'error');
            this.updateStatus({
                icon: '❌',
                text: 'Analysis failed',
                detail: error.message
            });
        } finally {
            this.showLoading(false);
        }
    }
    
    handleAnalysisResult(results) {
        if (!results || results.length === 0) {
            this.updateStatus({
                icon: '📄',
                text: 'No content found',
                detail: 'No analyzable content on this page'
            });
            return;
        }
        
        // Calculate overall statistics
        const totalItems = results.length;
        const suspiciousItems = results.filter(r => r.authenticity_score < this.settings.threshold).length;
        const avgScore = results.reduce((sum, r) => sum + r.authenticity_score, 0) / totalItems;
        const avgTime = results.reduce((sum, r) => sum + r.analysis_time, 0) / totalItems;
        
        // Update session statistics
        this.stats.totalAnalyzed += totalItems;
        this.stats.suspiciousFound += suspiciousItems;
        this.stats.totalScore += results.reduce((sum, r) => sum + r.authenticity_score, 0);
        this.stats.totalTime += results.reduce((sum, r) => sum + r.analysis_time, 0);
        
        this.saveStats();
        this.updateUI();
        
        // Update status based on results
        let statusIcon, statusText, statusDetail;
        
        if (suspiciousItems === 0) {
            statusIcon = '✅';
            statusText = 'All content authentic';
            statusDetail = `${totalItems} items analyzed, avg score: ${(avgScore * 100).toFixed(1)}%`;
        } else if (suspiciousItems < totalItems / 2) {
            statusIcon = '⚠️';
            statusText = 'Some suspicious content';
            statusDetail = `${suspiciousItems}/${totalItems} items flagged`;
        } else {
            statusIcon = '❌';
            statusText = 'High AI content detected';
            statusDetail = `${suspiciousItems}/${totalItems} items flagged`;
        }
        
        this.updateStatus({
            icon: statusIcon,
            text: statusText,
            detail: statusDetail
        });
    }
    
    updateStatus(status) {
        document.getElementById('statusIcon').textContent = status.icon;
        document.getElementById('statusText').textContent = status.text;
        document.getElementById('statusDetail').textContent = status.detail;
    }
    
    showLoading(show) {
        const loadingSection = document.getElementById('loadingSection');
        const statusCard = document.getElementById('statusCard');
        
        if (show) {
            loadingSection.style.display = 'block';
            statusCard.style.opacity = '0.5';
        } else {
            loadingSection.style.display = 'none';
            statusCard.style.opacity = '1';
        }
    }
    
    showMessage(message, type) {
        const messageArea = document.getElementById('messageArea');
        
        if (type === 'clear') {
            messageArea.innerHTML = '';
            return;
        }
        
        const messageDiv = document.createElement('div');
        messageDiv.className = type;
        messageDiv.textContent = message;
        
        messageArea.innerHTML = '';
        messageArea.appendChild(messageDiv);
        
        // Auto-clear after 3 seconds
        setTimeout(() => {
            if (messageArea.contains(messageDiv)) {
                messageArea.removeChild(messageDiv);
            }
        }, 3000);
    }
    
    async sendMessageToTab(message) {
        try {
            const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
            if (tabs.length > 0) {
                await chrome.tabs.sendMessage(tabs[0].id, message);
            }
        } catch (error) {
            console.error('Error sending message to tab:', error);
        }
    }
    
    openSettings() {
        // For now, just show a simple alert
        // In a full implementation, this would open a settings page
        alert('Settings page would open here. For now, use the toggles above to configure the extension.');
    }
}

// Initialize popup when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new PopupController();
});

// Listen for messages from content script
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === 'updatePopup') {
        // Handle updates from content script
        console.log('Popup update received:', request);
    }
});
