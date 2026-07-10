// Main JS code for Legal RAG UI

let currentSessionId = 'new-session';
let currentStrategy = 'agentic';
let activePanelTab = 'trace';

const API_BASE = '/api';

// DOM Elements
const sessionList = document.getElementById('session-list');
const btnNewChat = document.getElementById('btn-new-chat');
const currentSessionTitle = document.getElementById('current-session-title');
const strategySelector = document.getElementById('strategy-selector');
const chatMessages = document.getElementById('chat-messages');
const welcomeScreen = document.getElementById('welcome-screen');
const chatInput = document.getElementById('chat-input');
const btnSend = document.getElementById('btn-send');
const rightPanelTrace = document.getElementById('panel-content-trace');
const rightPanelSources = document.getElementById('panel-content-sources');

// File Upload DOM Elements
const imageUpload = document.getElementById('image-upload');
const imagePreviewContainer = document.getElementById('image-preview-container');
const imagePreview = document.getElementById('image-preview');
const btnRemoveImage = document.getElementById('btn-remove-image');

let selectedImageFile = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    loadSessions();
    setupEventListeners();
    initStrategySelector();
});

function setupEventListeners() {
    // New Chat Click
    btnNewChat.addEventListener('click', startNewChat);

    // Send Message Click
    btnSend.addEventListener('click', handleSendMessage);
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    });

    // Panel Tabs Switching
    document.querySelectorAll('.panel-tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.panel-tab-btn').forEach(b => b.classList.remove('active', 'text-slate-100', 'border-blue-500'));
            document.querySelectorAll('.panel-tab-btn').forEach(b => b.classList.add('text-slate-400'));
            
            btn.classList.add('active', 'text-slate-100', 'border-blue-500');
            btn.classList.remove('text-slate-400');
            
            activePanelTab = btn.getAttribute('data-panel');
            if (activePanelTab === 'trace') {
                rightPanelTrace.classList.remove('hidden');
                rightPanelSources.classList.add('hidden');
            } else {
                rightPanelTrace.classList.add('hidden');
                rightPanelSources.classList.remove('hidden');
            }
        });
    });

    // Sample Query Clicks
    document.querySelectorAll('.sample-query-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const queryText = btn.innerText.replace(/^[A-Za-z\-]+:\s*/, '').trim();
            chatInput.value = queryText;
            handleSendMessage();
        });
    });

    // Image Upload Handling
    imageUpload.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            selectedImageFile = file;
            const reader = new FileReader();
            reader.onload = (event) => {
                imagePreview.src = event.target.result;
                imagePreviewContainer.classList.remove('hidden');
            };
            reader.readAsDataURL(file);
        }
    });

    // Remove Image Click
    btnRemoveImage.addEventListener('click', () => {
        selectedImageFile = null;
        imageUpload.value = '';
        imagePreviewContainer.classList.add('hidden');
        imagePreview.src = '';
    });
}

function initStrategySelector() {
    document.querySelectorAll('.strategy-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.strategy-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentStrategy = btn.getAttribute('data-strategy');
        });
    });
}

// Sidebar Session Management
async function loadSessions() {
    try {
        const res = await fetch(`${API_BASE}/history/sessions`);
        if (!res.ok) throw new Error("Failed to fetch sessions");
        const sessions = await res.json();
        
        sessionList.innerHTML = '';
        if (sessions.length === 0) {
            sessionList.innerHTML = '<div class="text-center py-8 text-slate-500 text-sm">Chưa có phiên chat nào</div>';
            return;
        }
        
        sessions.forEach(s => {
            const div = document.createElement('div');
            div.className = `p-3.5 rounded-xl cursor-pointer hover:bg-slate-800/40 border border-transparent transition-all flex items-center gap-3 ${s.session_id === currentSessionId ? 'bg-slate-850 border-slate-800 text-white' : 'text-slate-400'}`;
            div.innerHTML = `
                <i class="fa-regular fa-comments text-base"></i>
                <div class="flex-1 truncate text-xs font-medium">${s.title}</div>
            `;
            div.addEventListener('click', () => selectSession(s.session_id, s.title));
            sessionList.appendChild(div);
        });
    } catch (e) {
        console.error(e);
    }
}

function startNewChat() {
    currentSessionId = 'new-session';
    currentSessionTitle.innerText = 'Phiên làm việc mới';
    welcomeScreen.classList.remove('hidden');
    chatMessages.innerHTML = '';
    chatMessages.appendChild(welcomeScreen);
    rightPanelTrace.innerHTML = '<div class="text-slate-500 text-sm text-center py-12">Hỏi đáp điều gì đó để xem cây vết phân tích hệ thống</div>';
    rightPanelSources.innerHTML = '<div class="text-slate-500 text-sm text-center py-12">Không có căn cứ tài liệu nào được sử dụng</div>';
    loadSessions();
}

async function selectSession(sessionId, title) {
    currentSessionId = sessionId;
    currentSessionTitle.innerText = title;
    welcomeScreen.classList.add('hidden');
    chatMessages.innerHTML = '';
    
    // Add loader
    showLoading();
    
    try {
        const res = await fetch(`${API_BASE}/history/sessions/${sessionId}`);
        if (!res.ok) throw new Error("Failed to fetch messages");
        const data = await res.json();
        
        hideLoading();
        
        data.messages.forEach(msg => {
            appendMessage(msg.role, msg.content, msg.sources);
        });
    } catch (e) {
        hideLoading();
        console.error(e);
    }
    
    // Refresh sidebar highlighting
    loadSessions();
}

// Message Sending
async function handleSendMessage() {
    const question = chatInput.value.trim();
    if (!question && !selectedImageFile) return;

    if (currentSessionId === 'new-session') {
        currentSessionId = 'session_' + Math.random().toString(36).substring(2, 11);
    }

    welcomeScreen.classList.add('hidden');
    
    // Append User message
    appendMessage('user', question, null);
    chatInput.value = '';
    
    // Show bot thinking loading bubble
    showLoading();

    // Prepare inputs
    const trace = [];
    
    try {
        let res;
        
        if (selectedImageFile) {
            // Multimodal image query (Multipart Form Data)
            const formData = new FormData();
            formData.append('file', selectedImageFile);
            formData.append('strategy', currentStrategy);
            formData.append('session_id', currentSessionId);
            formData.append('k', 5);
            formData.append('question', question || "Hãy trích xuất và phân tích văn bản từ hình ảnh này.");

            res = await fetch(`${API_BASE}/query/image`, {
                method: 'POST',
                body: formData
            });
            
            // Clean up upload image state
            btnRemoveImage.click();
        } else {
            // Text-only query (JSON)
            res = await fetch(`${API_BASE}/query`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question: question,
                    strategy: currentStrategy,
                    session_id: currentSessionId,
                    k: 5
                })
            });
        }

        if (!res.ok) throw new Error("Query API error");
        const data = await res.json();
        
        hideLoading();
        
        // Append bot message with sources
        appendMessage('assistant', data.answer, data.sources);
        
        // Render trace steps
        renderTrace(data.trace, data.latency_ms);
        
        // Render sources list
        renderSources(data.sources);

    } catch (e) {
        hideLoading();
        appendMessage('assistant', "Lỗi kết nối hoặc xử lý API. Vui lòng kiểm tra lại dịch vụ Backend.", null);
        console.error(e);
    }
    
    loadSessions();
}

// DOM Rendering
function appendMessage(role, content, sources) {
    const div = document.createElement('div');
    div.className = role === 'user' ? 'user-msg p-4 font-normal text-sm border border-slate-700/50' : 'bot-msg p-5 text-sm border border-slate-800/80 space-y-4';
    
    // Replace citations [doc_id] with clickable badges
    let formattedContent = content;
    if (sources && sources.length > 0) {
        sources.forEach(src => {
            const regex = new RegExp(`\\[${src.doc_id}\\]`, 'g');
            formattedContent = formattedContent.replace(regex, `<span class="bg-blue-600/20 text-blue-400 border border-blue-500/30 text-xs px-1.5 py-0.5 rounded cursor-pointer font-bold inline-block mx-0.5 hover:bg-blue-500 hover:text-white transition-all" onclick="highlightSource('${src.doc_id}')">[${src.doc_id}]</span>`);
        });
    }

    // Basic markdown paragraphs to HTML
    formattedContent = formattedContent.replace(/\n/g, '<br>');

    div.innerHTML = formattedContent;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showLoading() {
    const div = document.createElement('div');
    div.id = 'bot-loader';
    div.className = 'bot-msg p-5 text-sm border border-slate-850 flex items-center gap-3 max-w-[200px] bg-[#0c0e12] pulsing-loader';
    div.innerHTML = `
        <div class="flex gap-1.5">
            <span class="w-2.5 h-2.5 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0s"></span>
            <span class="w-2.5 h-2.5 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0.2s"></span>
            <span class="w-2.5 h-2.5 bg-blue-500 rounded-full animate-bounce" style="animation-delay: 0.4s"></span>
        </div>
        <span class="text-xs text-slate-400 font-medium">Hệ thống đang xử lý...</span>
    `;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function hideLoading() {
    const loader = document.getElementById('bot-loader');
    if (loader) loader.remove();
}

function renderTrace(traceSteps, latencyMs) {
    rightPanelTrace.innerHTML = `
        <div class="text-slate-400 text-xs flex items-center justify-between border-b border-slate-800/80 pb-3">
            <span>Thời gian xử lý:</span>
            <span class="text-cyan-400 font-bold font-mono">${latencyMs.toFixed(0)} ms</span>
        </div>
    `;
    
    if (!traceSteps || traceSteps.length === 0) {
        rightPanelTrace.innerHTML += '<div class="text-slate-500 text-sm text-center py-12">Không có vết phân tích nào.</div>';
        return;
    }
    
    traceSteps.forEach(step => {
        const card = document.createElement('div');
        card.className = 'trace-card flex gap-4';
        card.innerHTML = `
            <div class="w-10 h-10 rounded-xl bg-slate-800/80 border border-slate-700/50 flex items-center justify-center text-base shrink-0">
                ${step.icon}
            </div>
            <div class="space-y-1">
                <h4 class="font-semibold text-xs text-slate-100">${step.label}</h4>
                <p class="text-[11px] text-slate-400 leading-normal">${step.detail}</p>
            </div>
        `;
        rightPanelTrace.appendChild(card);
    });
}

function renderSources(sources) {
    rightPanelSources.innerHTML = '';
    if (!sources || sources.length === 0) {
        rightPanelSources.innerHTML = '<div class="text-slate-500 text-sm text-center py-12">Không có căn cứ tài liệu nào được sử dụng</div>';
        return;
    }
    
    sources.forEach(src => {
        const div = document.createElement('div');
        div.id = `panel-src-${src.doc_id}`;
        div.className = 'p-4 rounded-2xl bg-slate-800/25 border border-slate-800/80 hover:border-blue-500/50 transition-all duration-300 space-y-2';
        div.innerHTML = `
            <div class="flex items-start justify-between gap-3">
                <div class="font-bold text-xs text-blue-400 cursor-pointer hover:underline" onclick="highlightSource('${src.doc_id}')">[${src.doc_id}]</div>
                <div class="text-[10px] text-slate-500 font-medium">${src.doc_type || 'Văn bản'} | ${src.authority || 'Chính phủ'}</div>
            </div>
            <h4 class="font-semibold text-[11px] text-slate-200 leading-snug">${src.title}</h4>
            <div class="text-[11px] text-slate-400 bg-slate-900/40 p-2.5 rounded-xl border border-slate-850/50 leading-relaxed max-h-40 overflow-y-auto font-mono">
                ${src.page_content}
            </div>
        `;
        rightPanelSources.appendChild(div);
    });
}

// Citation click functionality: auto switch tab and highlight source card
function highlightSource(docId) {
    // Activate sources tab
    const sourcesTabBtn = document.querySelector('[data-panel="sources"]');
    if (sourcesTabBtn) sourcesTabBtn.click();
    
    // Highlight element
    const el = document.getElementById(`panel-src-${docId}`);
    if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        el.classList.add('border-blue-500', 'bg-blue-500/5');
        setTimeout(() => {
            el.classList.remove('border-blue-500', 'bg-blue-500/5');
        }, 1500);
    }
}
