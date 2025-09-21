// Background script for AI Content Authenticity Detector browser extension

class BackgroundController {
    constructor() {
        this.apiUrl = 'http://localhost:8000/api/v1';
        this.analysisQueue = [];
        this.isProcessingQueue = false;
        
        this.init();
    }
    
    init() {
        this.setupEventListeners();
        this.setupContextMenu();
        console.log('AI Content Authenticity Detector background script initialized');
    }
    
    setupEventListeners() {
        // Handle extension installation
        chrome.runtime.onInstalled.addListener((details) => {
            if (details.reason === 'install') {
                this.handleInstall();
            } else if (details.reason === 'update') {
                this.handleUpdate(details.previousVersion);
            }
        });
        
        // Handle messages from content scripts and popup
        chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
            this.handleMessage(request, sender, sendResponse);
            return true; // Keep message channel open for async responses
        });
        
        // Handle tab updates
        chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
            if (changeInfo.status === 'complete' && tab.url) {
                this.handleTabUpdate(tabId, tab);
            }
        });
        
        // Handle tab activation
        chrome.tabs.onActivated.addListener((activeInfo) => {
            this.handleTabActivation(activeInfo.tabId);
        });
    }
    
    setupContextMenu() {
        // Create context menu items
        chrome.contextMenus.create({
            id: 'analyze-text',
            title: 'Analyze selected text',
            contexts: ['selection'],
            documentUrlPatterns: ['http://*/*', 'https://*/*']
        });
        
        chrome.contextMenus.create({
            id: 'analyze-page',
            title: 'Analyze entire page',
            contexts: ['page'],
            documentUrlPatterns: ['http://*/*', 'https://*/*']
        });
        
        chrome.contextMenus.create({
            id: 'separator-1',
            type: 'separator',
            contexts: ['selection', 'page']
        });
        
        chrome.contextMenus.create({
            id: 'toggle-auto-detect',
            title: 'Toggle auto-detection',
            contexts: ['page'],
            type: 'checkbox',
            checked: true
        });
        
        // Handle context menu clicks
        chrome.contextMenus.onClicked.addListener((info, tab) => {
            this.handleContextMenuClick(info, tab);
        });
    }
    
    async handleMessage(request, sender, sendResponse) {
        try {
            switch (request.action) {
                case 'analyzeText':
                    const result = await this.analyzeText(request.text);
                    sendResponse({ success: true, result });
                    break;
                
                case 'queueAnalysis':
                    this.queueAnalysis(request.data, sender.tab.id);
                    sendResponse({ success: true });
                    break;
                
                case 'getApiStatus':
                    const status = await this.checkApiStatus();
                    sendResponse({ success: true, status });
                    break;
                
                case 'updateBadge':
                    this.updateBadge(sender.tab.id, request.data);
                    sendResponse({ success: true });
                    break;
                
                default:
                    console.warn('Unknown message action:', request.action);
                    sendResponse({ success: false, error: 'Unknown action' });
            }
        } catch (error) {
            console.error('Error handling message:', error);
            sendResponse({ success: false, error: error.message });
        }
    }
    
    async handleContextMenuClick(info, tab) {
        try {
            switch (info.menuItemId) {
                case 'analyze-text':
                    if (info.selectionText) {
                        await this.analyzeSelectedText(info.selectionText, tab.id);
                    }
                    break;
                
                case 'analyze-page':
                    await this.analyzePageContent(tab.id);
                    break;
                
                case 'toggle-auto-detect':
                    await this.toggleAutoDetection(info.checked);
                    break;
            }
        } catch (error) {
            console.error('Error handling context menu click:', error);
        }
    }
    
    async handleInstall() {
        // Set default settings
        const defaultSettings = {
            autoDetect: true,
            showConfidence: true,
            highlightSuspicious: true,
            threshold: 0.7,
            apiUrl: this.apiUrl
        };
        
        await chrome.storage.sync.set({ detectorSettings: defaultSettings });
        
        // Initialize statistics
        const defaultStats = {
            totalAnalyzed: 0,
            suspiciousFound: 0,
            totalScore: 0,
            totalTime: 0,
            installDate: Date.now()
        };
        
        await chrome.storage.local.set({ detectorStats: defaultStats });
        
        // Show welcome notification
        this.showNotification('welcome', {
            title: 'AI Content Detector Installed',
            message: 'Extension is ready to detect AI-generated content!'
        });
        
        console.log('Extension installed and initialized');
    }
    
    async handleUpdate(previousVersion) {
        console.log(`Extension updated from ${previousVersion}`);
        
        // Perform any migration tasks here
        // For now, just show update notification
        this.showNotification('update', {
            title: 'AI Content Detector Updated',
            message: 'Extension has been updated with new features!'
        });
    }
    
    async handleTabUpdate(tabId, tab) {
        // Reset badge when navigating to new page
        this.updateBadge(tabId, { count: 0, status: 'ready' });
        
        // Check if auto-detection is enabled
        const settings = await this.getSettings();
        if (settings.autoDetect && this.isAnalyzableUrl(tab.url)) {
            // Inject content script if needed
            try {
                await chrome.scripting.executeScript({
                    target: { tabId: tabId },
                    files: ['content.js']
                });
            } catch (error) {
                // Content script might already be injected
                console.debug('Content script injection skipped:', error.message);
            }
        }
    }
    
    async handleTabActivation(tabId) {
        // Update context menu state based on current tab
        try {
            const settings = await this.getSettings();
            chrome.contextMenus.update('toggle-auto-detect', {
                checked: settings.autoDetect
            });
        } catch (error) {
            console.error('Error updating context menu:', error);
        }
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
            console.error('Error analyzing text:', error);
            throw error;
        }
    }
    
    async analyzeSelectedText(text, tabId) {
        try {
            this.updateBadge(tabId, { status: 'analyzing' });
            
            const result = await this.analyzeText(text);
            
            // Send result to content script
            await chrome.tabs.sendMessage(tabId, {
                action: 'showAnalysisResult',
                result: result,
                text: text.substring(0, 100) + (text.length > 100 ? '...' : '')
            });
            
            this.updateBadge(tabId, { 
                status: result.is_authentic ? 'authentic' : 'suspicious',
                count: 1 
            });
            
        } catch (error) {
            console.error('Error analyzing selected text:', error);
            this.updateBadge(tabId, { status: 'error' });
        }
    }
    
    async analyzePageContent(tabId) {
        try {
            this.updateBadge(tabId, { status: 'analyzing' });
            
            // Send message to content script to analyze page
            const response = await chrome.tabs.sendMessage(tabId, {
                action: 'analyzePage'
            });
            
            if (response && response.success) {
                const results = response.results;
                const suspiciousCount = results.filter(r => !r.is_authentic).length;
                
                this.updateBadge(tabId, { 
                    status: suspiciousCount > 0 ? 'suspicious' : 'authentic',
                    count: results.length,
                    suspicious: suspiciousCount
                });
            } else {
                throw new Error('Analysis failed');
            }
            
        } catch (error) {
            console.error('Error analyzing page content:', error);
            this.updateBadge(tabId, { status: 'error' });
        }
    }
    
    queueAnalysis(data, tabId) {
        this.analysisQueue.push({ data, tabId, timestamp: Date.now() });
        
        if (!this.isProcessingQueue) {
            this.processAnalysisQueue();
        }
    }
    
    async processAnalysisQueue() {
        if (this.isProcessingQueue || this.analysisQueue.length === 0) {
            return;
        }
        
        this.isProcessingQueue = true;
        
        try {
            while (this.analysisQueue.length > 0) {
                const item = this.analysisQueue.shift();
                
                try {
                    const result = await this.analyzeText(item.data.text);
                    
                    // Send result back to content script
                    await chrome.tabs.sendMessage(item.tabId, {
                        action: 'analysisComplete',
                        id: item.data.id,
                        result: result
                    });
                    
                } catch (error) {
                    console.error('Error processing queued analysis:', error);
                    
                    // Send error back to content script
                    await chrome.tabs.sendMessage(item.tabId, {
                        action: 'analysisError',
                        id: item.data.id,
                        error: error.message
                    });
                }
                
                // Small delay to prevent overwhelming the API
                await this.delay(100);
            }
        } finally {
            this.isProcessingQueue = false;
        }
    }
    
    async toggleAutoDetection(enabled) {
        const settings = await this.getSettings();
        settings.autoDetect = enabled;
        await chrome.storage.sync.set({ detectorSettings: settings });
        
        // Notify all tabs about the setting change
        const tabs = await chrome.tabs.query({});
        for (const tab of tabs) {
            try {
                await chrome.tabs.sendMessage(tab.id, {
                    action: 'settingChanged',
                    setting: 'autoDetect',
                    value: enabled
                });
            } catch (error) {
                // Tab might not have content script
            }
        }
    }
    
    updateBadge(tabId, data) {
        let text = '';
        let color = '#666';
        
        switch (data.status) {
            case 'analyzing':
                text = '...';
                color = '#2196F3';
                break;
            case 'authentic':
                text = data.count ? data.count.toString() : '✓';
                color = '#4CAF50';
                break;
            case 'suspicious':
                text = data.suspicious ? data.suspicious.toString() : '!';
                color = '#FF9800';
                break;
            case 'error':
                text = '✗';
                color = '#F44336';
                break;
            default:
                text = '';
                color = '#666';
        }
        
        chrome.action.setBadgeText({ text: text, tabId: tabId });
        chrome.action.setBadgeBackgroundColor({ color: color, tabId: tabId });
    }
    
    async checkApiStatus() {
        try {
            const response = await fetch(`${this.apiUrl.replace('/api/v1', '')}/health`);
            return response.ok;
        } catch (error) {
            return false;
        }
    }
    
    async getSettings() {
        try {
            const result = await chrome.storage.sync.get(['detectorSettings']);
            return result.detectorSettings || {
                autoDetect: true,
                showConfidence: true,
                highlightSuspicious: true,
                threshold: 0.7
            };
        } catch (error) {
            console.error('Error getting settings:', error);
            return {};
        }
    }
    
    isAnalyzableUrl(url) {
        if (!url) return false;
        
        // Skip chrome:// pages, extensions, and other non-web URLs
        return url.startsWith('http://') || url.startsWith('https://');
    }
    
    showNotification(type, options) {
        if (chrome.notifications) {
            chrome.notifications.create({
                type: 'basic',
                iconUrl: 'icons/icon48.png',
                title: options.title,
                message: options.message
            });
        }
    }
    
    delay(ms) {
        return new Promise(resolve => setTimeout(resolve, ms));
    }
}

// Initialize background controller
new BackgroundController();
