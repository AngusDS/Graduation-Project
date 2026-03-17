import React, { useState, useRef, useEffect } from 'react';
import { 
  TrendingUp, TrendingDown, Activity, Send, Bot, User, 
  Loader2, ArrowLeft, Zap, BarChart3, Terminal, ShieldCheck,
  BookOpen, ChevronRight, HelpCircle, X, LineChart, Cpu
} from 'lucide-react';

// --- Custom CSS for Cyberpunk/Neon Style ---
const customStyles = `
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;600;800&display=swap');

  :root {
    --neon-cyan: #06b6d4;
    --neon-purple: #8b5cf6;
    --dark-bg: #0f172a;
  }

  body {
    font-family: 'Inter', sans-serif;
    background-color: var(--dark-bg);
    color: #e2e8f0;
  }

  /* Dynamic Background Grid */
  .cyber-grid {
    background-size: 40px 40px;
    background-image:
      linear-gradient(to right, rgba(6, 182, 212, 0.05) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(6, 182, 212, 0.05) 1px, transparent 1px);
    mask-image: radial-gradient(circle at center, black 40%, transparent 100%);
  }

  /* Keyframes */
  @keyframes scanline {
    0% { transform: translateY(-100%); }
    100% { transform: translateY(100%); }
  }
  @keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 10px rgba(6, 182, 212, 0.2); }
    50% { box-shadow: 0 0 25px rgba(6, 182, 212, 0.6); }
  }
  @keyframes float-slow {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-15px); }
  }

  /* Utility Classes */
  .font-mono-code {
    font-family: 'JetBrains Mono', monospace;
  }
  
  .animate-float {
    animation: float-slow 6s ease-in-out infinite;
  }

  /* Holographic Card */
  .holo-card {
    background: rgba(15, 23, 42, 0.6);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(6, 182, 212, 0.3);
    box-shadow: 0 0 15px rgba(6, 182, 212, 0.1);
    position: relative;
    overflow: hidden;
  }
  .holo-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--neon-cyan), transparent);
    opacity: 0.5;
  }

  /* Neon Button */
  .btn-neon {
    background: linear-gradient(45deg, rgba(6, 182, 212, 0.2), rgba(139, 92, 246, 0.2));
    border: 1px solid rgba(6, 182, 212, 0.5);
    color: #fff;
    text-shadow: 0 0 5px rgba(6, 182, 212, 0.8);
    transition: all 0.3s ease;
  }
  .btn-neon:hover:not(:disabled) {
    background: linear-gradient(45deg, rgba(6, 182, 212, 0.4), rgba(139, 92, 246, 0.4));
    box-shadow: 0 0 20px rgba(6, 182, 212, 0.4);
    border-color: var(--neon-cyan);
  }

  /* Input Glow */
  .input-cyber:focus {
    box-shadow: 0 0 15px rgba(139, 92, 246, 0.3);
    border-color: var(--neon-purple);
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #0f172a; }
  ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: #475569; }
`;

// --- TypeScript Interfaces ---
interface AnalysisData {
  symbol: string;
  direction: 'up' | 'down';
  emoji: string;
  confidence: number;
  chartImage: string | null;
  n8nCharts?: string[];
  analysis: string;
}

interface Message {
  id: number;
  type: 'user' | 'assistant';
  content?: string;
  data?: AnalysisData | null;
  timestamp: Date;
}

const StockAnalysisApp: React.FC = () => {
  // 把 n8n 的結構化 JSON 轉成一整段 Markdown 字串
  const buildMarkdownFromStructuredJson = (n8nData: any): string => {
    if (
      !n8nData ||
      !n8nData.analysis ||
      !n8nData.overall_evaluation ||
      !n8nData.investment_strategy_notes
    ) {
      return 'n8n 未提供分析文字。';
    }

    const a = n8nData.analysis;
    const o = n8nData.overall_evaluation;
    const s = n8nData.investment_strategy_notes;
    const parts: string[] = [];

    // 技術面
    parts.push('### 📈 技術面');
    parts.push(a.technical || '（目前無數據）');

    // 籌碼面
    parts.push('### 📊 籌碼面');
    parts.push(a.chip || '（目前無法取得完整籌碼資料）');

    // 基本面
    parts.push('### 🧱 基本面');
    parts.push(a.fundamental || '（目前無法取得完整基本面資料）');

    // 消息面
    parts.push('### 📰 消息面');
    parts.push(a.news || '（目前無重大消息或無法取得資料）');

    // 統整評價
    parts.push('---');
    parts.push('📌 統整評價');
    parts.push(`情緒方向：${o.sentiment || '未知'}`);

    if (Array.isArray(o.reasons) && o.reasons.length > 0) {
      parts.push('');
      parts.push('主要理由：');
      o.reasons.forEach((r: string) => {
        parts.push(`- ${r}`);
      });
    }

    if (o.risks_opportunities) {
      const ro = o.risks_opportunities;
      parts.push('');
      parts.push('未來短線或中線可能的風險與機會：');
      if (ro.opportunities) parts.push(`- 機會：${ro.opportunities}`);
      if (ro.risks) parts.push(`- 風險：${ro.risks}`);
    }

    // 投資策略
    if (s) {
      parts.push('---');
      parts.push('📌 投資策略建議：');
      if (s.summary) parts.push(`- 總結：${s.summary}`);
      if (s.strategy) parts.push(`- 策略：${s.strategy}`);
    }

    return parts.join('\n\n');
  };

  const [currentPage, setCurrentPage] = useState('input');
  const [ticker, setTicker] = useState('');
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [analysisData, setAnalysisData] = useState<AnalysisData | null>(null);
  const [error, setError] = useState('');
  const [isManualOpen, setIsManualOpen] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // API Configuration
  const API_BASE = 'http://127.0.0.1:8000/api';

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const addMessage = (type: 'user' | 'assistant', content: string, data: AnalysisData | null = null) => {
    const newMessage: Message = {
      id: Date.now(),
      type,
      content,
      data,
      timestamp: new Date()
    };
    setMessages(prev => [...prev, newMessage]);
  };

  // --- 手動渲染 Markdown 的核心邏輯 (自動亮顯數字版) ---
  const renderMarkdown = (markdown: string) => {
    if (!markdown) return null;

    // ★★★ 核心修改區：文字處理小工具 ★★★
    // 內層小工具：處理行內的粗體與數字自動上色
    const formatLine = (text: string) => {
      // 1. 先處理 Markdown 粗體 (**text**)
      const parts = text.split('**');

      return parts.map((part, index) => {
        if (index % 2 === 1) {
          // 粗體部分維持亮青色 (或是您想要的顏色)
          return <span key={`bold-${index}`} className="font-bold text-cyan-300">{part}</span>;
        }

        // 2. 處理數字：使用正則表達式抓取 (可選的Q + 數字 + 單位)
        // 修改重點：在開頭加入 (?:Q|q)? 表示數字前面可以有一個 Q 或 q
        const splitRegex = /((?:Q|q)?[0-9,.]+(?:%|萬|億|兆|張|元|月|日|點)?)/g;
        
        return part.split(splitRegex).map((subPart, subIndex) => {
           // 檢查切出來的這一塊是不是符合格式
           // 修改重點：同樣在開頭加入 (?:Q|q)?
           const matchRegex = /^(?:Q|q)?[0-9,.]+(?:%|萬|億|兆|張|元|月|日|點)?$/;
           
           if (matchRegex.test(subPart) && subPart.trim() !== '.' && subPart.trim() !== ',') {
              // 統一使用淺藍色 (text-cyan-200) 且無發光
              return <span key={`num-${index}-${subIndex}`} className="text-cyan-200 font-bold">{subPart}</span>;
           }
           // 不是數字，顯示原本文字
           return subPart;
        });
      });
    };

    // --- 以下為原本的 Markdown 區塊渲染邏輯 (未更動，但會呼叫新的 formatLine) ---
    return markdown.split('\n').map((line, index) => {
      const trimmed = line.trim();
      
      // 1. 分隔線
      if (trimmed === '---' || trimmed === '***') {
        return <hr key={index} className="my-4 border-t border-cyan-500/30 shadow-[0_0_10px_rgba(6,182,212,0.2)]" />;
      }

      // 2. H1
      if (line.startsWith('# ')) {
        return <h1 key={index} className="text-xl font-bold text-cyan-400 mt-4 mb-2 font-mono-code border-b border-cyan-900/50 pb-1">{line.substring(2)}</h1>;
      }
      
      // 3. H2
      if (line.startsWith('## ')) {
        return <h2 key={index} className="text-lg font-bold text-purple-400 mt-3 mb-2 flex items-center gap-2 font-mono-code"><Cpu className="w-4 h-4" />{line.substring(3)}</h2>;
      }

      // 4. H3 (亮黃色)
      if (line.startsWith('### ')) {
        return <h3 key={index} className="text-base font-bold text-yellow-400 mt-2 mb-1 pl-2 border-l-2 border-yellow-500/50 font-mono-code">{line.substring(4)}</h3>;
      }

      // 5. Blockquote
      if (line.startsWith('> ')) {
        return <div key={index} className="border-l-2 border-cyan-500 pl-3 py-1 my-2 bg-cyan-950/30 text-cyan-100 italic text-sm">{formatLine(line.substring(2))}</div>;
      }

      // 6. List (- or *)
      if (line.startsWith('- ') || line.startsWith('* ')) {
        return (
          <li key={index} className="ml-4 text-sm text-slate-300 list-none flex items-start gap-2 mb-1">
            <span className="w-1.5 h-1.5 bg-purple-500 rounded-sm mt-1.5 shrink-0 shadow-[0_0_5px_rgba(139,92,246,0.5)]"></span>
            <span className="flex-1">{formatLine(line.substring(2))}</span>
          </li>
        );
      }

      // 7. Number List
      const numberMatch = line.match(/^(\d+)\.\s+(.*)/);
      if (numberMatch) {
        return (
          <div key={index} className="ml-4 text-sm text-slate-300 flex items-start gap-2 mb-1">
            <span className="font-mono-code text-cyan-500 font-bold mt-0.5">{numberMatch[1]}.</span>
            <span className="flex-1">{formatLine(numberMatch[2])}</span>
          </div>
        );
      }

      // 8. Empty
      if (!trimmed) return <div key={index} className="h-2"></div>;

      // 9. Normal Text
      return <p key={index} className="text-sm text-slate-300 mb-1 leading-relaxed">{formatLine(line)}</p>;
    });
  };

  // --- Logic: Start Analysis (Real API) ---
  const handleStartAnalysis = async () => {
    if (!ticker.trim()) {
      setError('錯誤: 股票代號不能為空');
      return;
    }
    if (loading) return;
    setError('');
    setLoading(true);
    setCurrentPage('chat');
    setMessages([]); // 清空舊訊息
    addMessage('user', ticker);

    try {
      // ★★★ 修正重點 1：先從輸入字串中「洗」出乾淨的股票代號 ★★★
      // 例如輸入 "3551 RSI"，這裡會切出 "3551"，避免傳給 FastAPI 時報錯
      const cleanTicker = ticker.trim().split(/\s+/)[0];

      addMessage('assistant', `正在為您詳細分析 ${cleanTicker} 並產出分析報告...`);

      // 1. 請求 n8n (傳送完整指令，例如 "3551 RSI")
      const n8nResponse = await fetch(`${API_BASE}/n8n-proxy`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ userInput: ticker }),
      });

      if (!n8nResponse.ok) {
        const err = await n8nResponse.json();
        throw new Error(err.detail || 'n8n 代理請求失敗');
      }
      const n8nData = await n8nResponse.json();
      console.log('🔥 n8n (StartAnalysis) 回傳資料:', n8nData);

      // ★★★ 核心修正：將陣列中的多個物件「合併」成單一物件 ★★★
      // 原本是: const responseData = Array.isArray(n8nData) ? n8nData[0] : n8nData;
      // 改成下面這樣：使用 reduce 把 [{kline...}, {indicator...}, {output...}] 變成 {kline..., indicator..., output...}
      const responseData = Array.isArray(n8nData) 
        ? n8nData.reduce((acc, curr) => ({ ...acc, ...curr }), {}) 
        : n8nData;

      // ★★★ 支援讀取陣列格式的圖片網址 ★★★
      const n8nCharts: string[] = [];
      
      // 定義一個小工具：不管來的是字串還是陣列，通通轉成陣列
      const ensureArray = (data: any) => Array.isArray(data) ? data : (data ? [data] : []);

      // 展開陣列 (...spread) 並加入 n8nCharts
      if (responseData?.kline_url) {
        n8nCharts.push(...ensureArray(responseData.kline_url));
      }
      if (responseData?.indicator_url) {
        n8nCharts.push(...ensureArray(responseData.indicator_url));
      }

      // 處理文字報告
      let analysisTextFromResult = 'n8n 未提供分析文字。';
      if (
        responseData?.analysis &&
        responseData?.overall_evaluation &&
        responseData?.investment_strategy_notes
      ) {
        analysisTextFromResult = buildMarkdownFromStructuredJson(responseData);
      } else if (responseData?.output) {
        analysisTextFromResult = responseData.output;
      } else if (responseData?.result) {
        analysisTextFromResult = responseData.result;
      } else if (typeof responseData === 'string') {
        analysisTextFromResult = responseData;
      } else if (responseData?.text) {
        analysisTextFromResult = responseData.text;
      }
      
      addMessage('assistant', `正在取得 ${cleanTicker} 的技術分析與 K 線圖...`);

      // 2. 請求 FastAPI generate (傳送乾淨代號 cleanTicker)
      const generateResponse = await fetch(`${API_BASE}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        // ★★★ 這裡改成 cleanTicker，解決 "3551 RSI 無足夠資料" 的錯誤 ★★★
        body: JSON.stringify({ ticker: cleanTicker, window: 7, return_chart: true }),
      });

      if (!generateResponse.ok) {
        const err = await generateResponse.json();
        throw new Error(err.detail || '無法取得股票技術資料');
      }
      const generateData = await generateResponse.json();

      // 合併兩邊的結果
      const combinedAnalysisData = {
        symbol: generateData.symbol,
        direction: generateData.direction,
        emoji: generateData.emoji,
        confidence: generateData.confidence,
        chartImage: generateData.chart_base64 ? `data:image/png;base64,${generateData.chart_base64}` : null,
        n8nCharts: n8nCharts, // ★★★ 把抓到的 n8n 圖片放進去 ★★★
        analysis: analysisTextFromResult
      };
      
      setAnalysisData(combinedAnalysisData);
      addMessage('assistant', '', combinedAnalysisData);
      addMessage('assistant', '分析完成！有其他問題嗎？或輸入其他股票代號繼續分析 !');

    } catch (err) {
      const errorMessage = `系統錯誤: ${(err as Error).message}`;
      setError(errorMessage);
      addMessage('assistant', `❌ 分析失敗：${(err as Error).message}`);
    } finally {
      setLoading(false);
    }
  };

  // --- Logic: Send Chat Message (With Stock Detection) ---
  const handleSendMessage = async () => {
    const message = inputValue.trim();
    if (!message || loading) return;

    addMessage('user', message);
    setInputValue('');
    setLoading(true);

    // Regex: 拆解 "3167 rsi" -> Group 1 "3167", Group 4 " rsi"
    const stockPattern = /^([A-Za-z0-9]{1,6}(\.(TW|TWO))?)(\s+.*)?$/i;
    const match = message.match(stockPattern);
    const isStockCode = !!match;

    try {
      if (isStockCode) {
        const cleanTicker = match[1];

        // 1. 呼叫 n8n
        addMessage('assistant', `正在為您詳細分析 ${cleanTicker} 並產出分析報告...`);
        const n8nResponse = await fetch(`${API_BASE}/n8n-proxy`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ userInput: message }),
        });

        if (!n8nResponse.ok) {
          throw new Error('n8n Webhook 請求失敗');
        }

        const n8nData = await n8nResponse.json();
        
        // ★★★ 核心修正：資料結構檢查 ★★★
        console.log('🔥 n8n 原始回傳資料:', n8nData); // 打開瀏覽器 Console (F12) 可以看到這個 Log
        
        // 如果 n8n 回傳的是陣列 [ { ... } ]，我們取第一個元素；如果是物件 { ... } 則直接使用
        const responseData = Array.isArray(n8nData) ? n8nData[0] : n8nData;

        // ★★★ 收集圖片 (改用 responseData 讀取) ★★★
        // ★★★ 修正重點：支援讀取陣列格式的圖片網址 ★★★
        const n8nCharts: string[] = [];
        
        // 定義一個小工具：不管來的是字串還是陣列，通通轉成陣列
        const ensureArray = (data: any) => Array.isArray(data) ? data : (data ? [data] : []);

        // 展開陣列 (...spread) 並加入 n8nCharts
        if (responseData?.kline_url) {
          n8nCharts.push(...ensureArray(responseData.kline_url));
        }
        if (responseData?.indicator_url) {
          n8nCharts.push(...ensureArray(responseData.indicator_url));
        }

        // 處理 n8n 回傳的文字報告 (改用 responseData 讀取)
        let analysisTextFromResult = 'n8n 未提供分析文字';
        
        // 優先檢查結構化資料
        if (
          responseData?.analysis &&
          responseData?.overall_evaluation &&
          responseData?.investment_strategy_notes
        ) {
          analysisTextFromResult = buildMarkdownFromStructuredJson(responseData);
        } else if (responseData?.output) {
          analysisTextFromResult = responseData.output;
        } else if (responseData?.result) {
          analysisTextFromResult = responseData.result;
        } else if (typeof responseData === 'string') {
          analysisTextFromResult = responseData;
        } else if (responseData?.text) {
          analysisTextFromResult = responseData.text;
        }

        // 2. 呼叫 FastAPI
        addMessage('assistant', `正在為您取得 ${cleanTicker} 的技術分析...`);
        const generateResponse = await fetch(`${API_BASE}/generate`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ticker: cleanTicker, window: 7, return_chart: true }),
        });

        if (!generateResponse.ok) {
          throw new Error('無法取得股票技術資料');
        }

        const generateData = await generateResponse.json();
        
        // 合併結果
        const newAnalysisData = {
           symbol: generateData.symbol,
           direction: generateData.direction,
           emoji: generateData.emoji,
           confidence: generateData.confidence,
           chartImage: generateData.chart_base64 ? `data:image/png;base64,${generateData.chart_base64}` : null,
           n8nCharts: n8nCharts, 
           analysis: analysisTextFromResult
        };

        setAnalysisData(newAnalysisData);
        addMessage('assistant', '', newAnalysisData);
        addMessage('assistant', `${cleanTicker.toUpperCase()} 分析完成！有其他問題嗎？`);
        
      } else {
        // 非股票代號的一般對話
        const n8nResponse = await fetch(`${API_BASE}/n8n-proxy`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ userInput: message }),
        });

        if (!n8nResponse.ok) {
          throw new Error('n8n Webhook 請求失敗');
        }

        const n8nData = await n8nResponse.json();
        
        // ★★★ 核心修正：同樣使用 reduce 進行合併 ★★★
        console.log('🔥 n8n 回傳資料:', n8nData); 
        
        const responseData = Array.isArray(n8nData) 
          ? n8nData.reduce((acc, curr) => ({ ...acc, ...curr }), {}) 
          : n8nData;

        let responseText = '無回應';
        if (responseData?.output) responseText = responseData.output;
        else if (responseData?.result) responseText = responseData.result;
        else if (typeof responseData === 'string') responseText = responseData;
        else if (responseData?.text) responseText = responseData.text;
        
        addMessage('assistant', responseText);
      }
    } catch (err) {
      console.error(err); // 建議將錯誤也印在 Console
      addMessage('assistant', `❌ 處理請求時發生錯誤：${(err as Error).message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !loading) {
      e.preventDefault();
      currentPage === 'input' ? handleStartAnalysis() : handleSendMessage();
    }
  };

  const handleBackToInput = () => {
    setCurrentPage('input');
    setTicker('');
    setMessages([]);
    setAnalysisData(null);
  };


  // --- Background Component ---
  const CyberBackground = () => (
    <div className="fixed inset-0 z-0 bg-[#020617] overflow-hidden">
      {/* Grid */}
      <div className="absolute inset-0 cyber-grid opacity-40"></div>
      {/* Glow Orbs */}
      <div className="absolute top-[-10%] left-[-10%] w-[500px] h-[500px] bg-cyan-500/10 rounded-full blur-[120px] animate-pulse"></div>
      <div className="absolute bottom-[-10%] right-[-10%] w-[500px] h-[500px] bg-purple-500/10 rounded-full blur-[120px] animate-pulse" style={{animationDelay: '2s'}}></div>
      {/* Scanlines */}
      <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-[0.03] mix-blend-overlay"></div>
    </div>
  );

  // --- Manual/Sidebar Component ---
  const ManualSidebar = () => (
    <div className={`fixed right-0 top-0 bottom-0 z-50 flex items-center transition-transform duration-300 ease-out ${isManualOpen ? 'translate-x-0' : 'translate-x-[calc(100%-2px)]'}`}>
      
      {/* Toggle Button */}
      <button 
        onClick={() => setIsManualOpen(!isManualOpen)}
        className="absolute left-0 -translate-x-full mt-10 p-3 bg-slate-900 border-l border-t border-b border-cyan-500/50 rounded-l-xl text-cyan-400 shadow-[0_0_15px_rgba(6,182,212,0.2)] hover:text-white hover:bg-cyan-900/50 transition-colors flex flex-col items-center gap-1 group"
      >
        {isManualOpen ? <ChevronRight className="w-6 h-6" /> : <BookOpen className="w-6 h-6 animate-pulse" />}
        <span className="text-[10px] font-mono-code writing-vertical-lr py-2 tracking-widest opacity-70 group-hover:opacity-100">
           {isManualOpen ? 'CLOSE' : 'MANUAL'}
        </span>
      </button>

      {/* Manual Content */}
      <div className="h-[90vh] w-[320px] md:w-[360px] bg-slate-900/95 backdrop-blur-xl border-l border-y border-cyan-500/30 rounded-l-2xl shadow-2xl overflow-y-auto custom-scrollbar p-6 mr-0">
        <div className="flex items-center justify-between mb-6 border-b border-slate-700/50 pb-4">
          <h2 className="text-xl font-bold text-white flex items-center gap-2 font-mono-code">
            <HelpCircle className="w-5 h-5 text-cyan-400" />
            操作手冊
          </h2>
          <button onClick={() => setIsManualOpen(false)} className="text-slate-400 hover:text-white">
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="space-y-6">
          <div className="space-y-2">
            <h3 className="text-sm font-bold text-purple-400 font-mono-code uppercase tracking-wider flex items-center gap-2">
              <span className="w-1.5 h-1.5 bg-purple-500 rounded-sm"></span>
              STEP 01: 啟動分析
            </h3>
            <p className="text-slate-300 text-sm leading-relaxed">
              在前端輸入框中，輸入您想查詢的
              <span className="text-cyan-300 font-bold mx-1">股票代號</span>
              (例如: 2330, 0050) 並點擊「開始分析」啟動 AI 模型進行預測分析！<br />
              若<span className="text-cyan-300 font-bold mx-1">只輸入股票代號</span>，系統將輸出
              <span className="text-emerald-300 font-bold mx-1">基本面、籌碼面與消息面</span>
              的整合報告；若<span className="text-purple-300 font-bold mx-1">輸入「股票代號＋技術指標」</span>
              (例如：2330 rsi 或 2330 布林)，則僅會輸出
              <span className="text-purple-300 font-bold mx-1">技術面分析報告</span>，適合快速檢視技術指標狀態 ~
            </p>
            <div className="mt-3 p-3 bg-slate-800/50 rounded border border-slate-700/50">
              <p className="text-[11px] text-cyan-400 mb-2 font-mono-code font-bold">▼ 支援指令清單 (可輸入中文或英文)：</p>
              <div className="grid grid-cols-2 gap-y-1 gap-x-2 text-[11px] font-mono-code text-slate-300">
                <span className="hover:text-white transition-colors">• RSI (相對強弱)</span>
                <span className="hover:text-white transition-colors">• MACD (異同平滑)</span>
                <span className="hover:text-white transition-colors">• KD 指標</span>
                <span className="hover:text-white transition-colors">• CCI (順勢指標)</span>
                <span className="hover:text-white transition-colors">• 成交量 (Volume)</span>
                <span className="hover:text-white transition-colors">• K線圖 (Kline)</span>
                <span className="hover:text-white transition-colors">• WR (威廉指標)</span>
                {/* ★★★ 加入 col-span-2 獨佔一行，並強制不換行 ★★★ */}
                <span className="hover:text-white transition-colors col-span-2 whitespace-nowrap">• 布林通道 (Bollinger)</span>
                
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <h3 className="text-sm font-bold text-cyan-400 font-mono-code uppercase tracking-wider flex items-center gap-2">
              <span className="w-1.5 h-1.5 bg-cyan-500 rounded-sm"></span>
              STEP 02: 閱讀報告
            </h3>
            <p className="text-slate-300 text-sm leading-relaxed">
              系統將生成即時分析報告，包含：
              <ul className="mt-2 space-y-1 pl-4 border-l border-slate-700 ml-1">
                <li className="text-xs text-slate-400">📊 <span className="text-slate-200">7日 K 線縮圖</span> (可預覽走勢)</li>
                <li className="text-xs text-slate-400">📈 <span className="text-slate-200">技術指標圖</span> (如果有輸入技術指標)</li>
                <li className="text-xs text-slate-400">🤖 <span className="text-slate-200">AI 趨勢判讀</span> (多頭/空頭)</li>
                <li className="text-xs text-slate-400">🎯 <span className="text-slate-200">信心度指數</span></li>
              </ul>
            </p>
          </div>

          <div className="space-y-2">
            <h3 className="text-sm font-bold text-yellow-400 font-mono-code uppercase tracking-wider flex items-center gap-2">
              <span className="w-1.5 h-1.5 bg-yellow-500 rounded-sm"></span>
              STEP 03: 深度互動
            </h3>
            <p className="text-slate-300 text-sm leading-relaxed">
              分析完成後，您可以在下方對話框繼續提問，或直接輸入<span className="text-purple-300 font-bold mx-1">新的代號</span>來切換分析標的 !
            </p>
          </div>

          <div className="mt-8 p-4 bg-cyan-950/30 border border-cyan-500/20 rounded-lg">
             <div className="flex items-start gap-3">
               <ShieldCheck className="w-5 h-5 text-cyan-500 shrink-0 mt-0.5" />
               <div className="text-xs text-cyan-200/80 leading-relaxed">
                 <strong>免責聲明：</strong><br/>
                 本系統提供之數據僅供輔助參考，不代表任何投資建議 ! 金融市場波動劇烈，請審慎評估風險~
               </div>
             </div>
          </div>
        </div>
      </div>
    </div>
  );

  // --- Page: Input / Terminal ---
  if (currentPage === 'input') {
    return (
      <div className="min-h-screen relative flex items-center justify-center p-6 font-sans overflow-x-hidden">
        <style>{customStyles}</style>
        <CyberBackground />
        
        {/* Manual Sidebar */}
        <ManualSidebar />

        <div className="relative z-10 w-full max-w-3xl transition-all duration-300">
          <div className="holo-card rounded-xl p-10 md:p-16 text-center animate-float border-t-4 border-t-cyan-500">
            
            {/* Icon Glitch Effect */}
            <div className="relative inline-flex group mb-8">
              <div className="absolute inset-0 bg-cyan-500 blur-xl opacity-20 group-hover:opacity-40 transition-opacity duration-500"></div>
              <div className="relative w-24 h-24 bg-slate-900 rounded-2xl border border-cyan-500/30 flex items-center justify-center shadow-[0_0_30px_rgba(6,182,212,0.15)]">
                <Activity className="w-12 h-12 text-cyan-400 drop-shadow-[0_0_8px_rgba(6,182,212,0.8)]" />
              </div>
            </div>

            <h1 className="text-5xl md:text-6xl font-black text-white mb-2 tracking-tighter">
              智投<span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 to-purple-500">對話家</span>
            </h1>
            <p className="text-base font-bold text-purple-300 tracking-widest mb-8 uppercase">
              AI互動式金融預測平台
            </p>
            <p className="text-cyan-200/70 text-lg mb-12 font-medium tracking-wide">
              輸入股票代號，AI 將為您提供即時短期趨勢分析報告!
            </p>

            {/* Input Section */}
            <div className="relative max-w-lg mx-auto group">
               <div className="absolute -inset-0.5 bg-gradient-to-r from-cyan-500 to-purple-600 rounded-lg blur opacity-30 group-hover:opacity-80 transition duration-500"></div>
               <div className="relative flex bg-slate-900 rounded-lg overflow-hidden border border-slate-700">
                 <div className="pl-4 pr-2 flex items-center justify-center bg-slate-900/50 border-r border-slate-800">
                   <Terminal className="w-5 h-5 text-cyan-500" />
                 </div>
                 <input
                   type="text"
                   value={ticker}
                   onChange={(e) => setTicker(e.target.value)}
                   onKeyPress={handleKeyPress}
                   placeholder="請輸入股票代號"
                   disabled={loading}
                   className="flex-1 p-4 bg-transparent border-none focus:ring-0 text-xl font-bold text-white placeholder-slate-600 tracking-wider input-cyber"
                 />
                 <button
                   onClick={handleStartAnalysis}
                   disabled={loading || !ticker.trim()}
                   className="px-8 bg-cyan-600 hover:bg-cyan-500 text-white font-bold tracking-widest transition-all duration-200 disabled:bg-slate-800 disabled:text-slate-600 disabled:cursor-not-allowed hover:shadow-[0_0_20px_rgba(6,182,212,0.4)]"
                 >
                   {loading ? <Loader2 className="w-6 h-6 animate-spin" /> : '開始分析'}
                 </button>
               </div>
            </div>

            {/* Error Box */}
            {error && (
              <div className="mt-8 inline-flex items-center px-6 py-3 border border-red-500/50 bg-red-950/30 text-red-400 text-sm font-mono-code rounded">
                <ShieldCheck className="w-4 h-4 mr-3" /> {error}
              </div>
            )}
          </div>
        </div>
      </div>
    );
  }

  // --- Page: Chat / Interface ---
  return (
    <div className="h-screen flex flex-col relative overflow-hidden font-sans bg-slate-950">
      <style>{customStyles}</style>
      <CyberBackground />

      {/* Header */}
      <header className="relative z-20 bg-slate-900/80 backdrop-blur-md border-b border-slate-800 shadow-lg px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <div className="w-10 h-10 rounded bg-slate-800 border border-cyan-500/30 flex items-center justify-center text-cyan-400 shadow-[0_0_10px_rgba(6,182,212,0.2)]">
            <LineChart className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-100 flex items-center gap-2 tracking-wide">
              {analysisData?.symbol || '智投對話家'}
              <span className="px-2 py-0.5 rounded bg-cyan-500/10 border border-cyan-500/20 text-cyan-400 text-[10px] font-bold animate-pulse">LIVE</span>
            </h1>
          </div>
        </div>
        <button
          onClick={handleBackToInput}
          className="group flex items-center gap-2 px-4 py-2 rounded bg-slate-800 hover:bg-slate-700 text-slate-400 hover:text-white transition-all border border-slate-700 hover:border-slate-500"
        >
          <ArrowLeft className="w-4 h-4 group-hover:-translate-x-1 transition-transform" />
          <span className="text-xs font-mono-code">返回</span>
        </button>
      </header>

      {/* Chat Area */}
      <div className="flex-1 overflow-y-auto p-4 md:p-6 z-10 relative">
        <div className="max-w-3xl mx-auto space-y-8">
          {messages.map((msg) => {
            const isUser = msg.type === 'user';
            const isBot = msg.type === 'assistant';
            
            return (
              <div key={msg.id} className={`flex gap-4 ${isUser ? 'flex-row-reverse' : ''}`}>
                {/* Avatar */}
                <div className={`flex-shrink-0 w-10 h-10 rounded flex items-center justify-center border ${
                  isUser ? 'bg-purple-900/20 border-purple-500/50' : 'bg-cyan-900/20 border-cyan-500/50'
                }`}>
                  {isUser ? <User className="w-5 h-5 text-purple-400" /> : <Bot className="w-5 h-5 text-cyan-400" />}
                </div>

                {/* Content Bubble */}
                <div className={`flex-1 max-w-[85%] md:max-w-[75%]`}>
                  <div className={`p-1 rounded-lg ${
                     isUser 
                      ? 'bg-gradient-to-br from-purple-600 to-indigo-700' 
                      : 'holo-card'
                  }`}>
                    <div className={`p-5 rounded-md h-full w-full ${isUser ? 'bg-transparent' : 'bg-slate-900/80'}`}>
                    
                    {/* Specific Data Card for Bot */}
                    {isBot && msg.data ? (
                      <div className="space-y-4">
                        {/* HUD Header */}
                        <div className="flex items-center justify-between pb-3 border-b border-cyan-900/30">
                          <div className="flex items-center gap-4">
                            <span className="text-4xl filter drop-shadow-[0_0_5px_rgba(255,255,255,0.5)]">{msg.data.emoji}</span>
                            <div>
                              <div className={`text-xl font-black flex items-center gap-2 ${
                                msg.data.direction === 'up' ? 'text-red-400 drop-shadow-[0_0_3px_rgba(248,113,113,0.5)]' : 'text-green-400 drop-shadow-[0_0_3px_rgba(74,222,128,0.5)]'
                              }`}>
                                {msg.data.direction === 'up' ? '看漲 (BULLISH)' : '看跌 (BEARISH)'}
                                {msg.data.direction === 'up' ? <TrendingUp className="w-5 h-5" /> : <TrendingDown className="w-5 h-5" />}
                              </div>
                              <div className="text-base font-bold text-cyan-600/70 uppercase tracking-widest font-mono-code mt-1">
                                信心度 (Confidence): <span className="text-cyan-400">{msg.data.confidence}%</span>
                              </div>
                            </div>
                          </div>
                        </div>

                        {/* Chart Area - FastAPI Chart */}
                        {msg.data.chartImage && (
                          <div className="relative rounded overflow-hidden border border-slate-700/50 group max-w-[320px] mx-auto">
                            <div className="absolute inset-0 bg-cyan-500/5 opacity-0 group-hover:opacity-100 transition-opacity z-10"></div>
                            <img src={msg.data.chartImage} alt="Chart" className="w-full object-cover opacity-90" />
                            {/* Overlay Grid */}
                            <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-10"></div>
                          </div>
                        )}

                        {/* ★★★ 渲染 n8n 回傳的額外圖表 (RSI圖、標準K線圖) ★★★ */}
                        {msg.data.n8nCharts && msg.data.n8nCharts.map((url, idx) => (
                          <div key={idx} className="relative rounded overflow-hidden border border-slate-700/50 group w-full mx-auto mb-4">
                             {/* 加上 loading 效果，因為外部圖片載入較慢 */}
                             <div className="bg-slate-900 min-h-[150px] flex items-center justify-center">
                                <img 
                                  src={url} 
                                  alt={`Analysis Chart ${idx}`} 
                                  className="w-full object-cover opacity-90" 
                                  loading="lazy"
                                />
                             </div>
                             <div className="absolute bottom-0 left-0 bg-black/60 text-[10px] text-purple-400 px-2 py-0.5 font-mono-code">
                               {url.includes('candlestick') ? 'STANDARD K-LINE' : 'TECHNICAL INDICATOR'}
                             </div>
                          </div>
                        ))}

                        {/* Markdown Report */}
                        {msg.data.analysis && (
                          <div className="pt-2 text-slate-300">
                            {renderMarkdown(msg.data.analysis)}
                          </div>
                        )}

                      </div>
                    ) : (
                    <div className={`whitespace-pre-wrap leading-relaxed text-sm md:text-base ${isUser ? 'text-white font-medium' : 'text-slate-300'}`}>
                      {isUser ? (
                        msg.content
                      ) : (
                        renderMarkdown(msg.content || '')
                      )}
                    </div>
                    )}
                    </div>
                  </div>
                  
                  {/* Timestamp */}
                  <div className="text-[10px] px-1 mt-1 font-mono-code text-slate-600 uppercase">
                     {msg.timestamp.toLocaleTimeString('zh-TW', { hour: '2-digit', minute: '2-digit' })}
                  </div>
                </div>
              </div>
            );
          })}
          
          {/* Loading */}
          {loading && (
            <div className="flex gap-4 animate-pulse pl-2">
              <div className="w-10 h-10 rounded border border-cyan-500/30 bg-slate-900 flex items-center justify-center">
                <Bot className="w-5 h-5 text-cyan-500/50" />
              </div>
              <div className="flex items-center gap-3 text-cyan-500 font-mono-code text-sm">
                 <span className="w-2 h-2 bg-cyan-500 rounded-full animate-bounce"></span>
                 AI 正在分析市場數據中...
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input Footer */}
      <div className="z-20 p-4 bg-slate-900/90 border-t border-slate-800 backdrop-blur-sm">
        <div className="max-w-3xl mx-auto relative">
          <div className="flex gap-0 rounded-lg overflow-hidden border border-slate-700 shadow-lg ring-1 ring-cyan-500/20">
            <div className="bg-slate-800 px-4 flex items-center justify-center border-r border-slate-700">
               <Zap className="w-5 h-5 text-yellow-400 animate-pulse" />
            </div>
            <input
              type="text"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="輸入您的問題或股票代號..."
              disabled={loading}
              className="flex-1 p-4 bg-slate-950 text-cyan-100 placeholder-slate-600 focus:outline-none text-sm"
            />
            <button
              onClick={handleSendMessage}
              disabled={loading || !inputValue.trim()}
              className="px-6 bg-cyan-700 hover:bg-cyan-600 text-white font-bold transition-colors disabled:bg-slate-800 disabled:text-slate-600"
            >
              <Send className="w-5 h-5" />
            </button>
          </div>
          <p className="text-center text-[12px] text-slate-600 mt-2 font-mono-code">
             💬 向 AI 提問關於 {analysisData?.symbol} 的任何問題或再輸入股票代號進行分析! • 按 Enter 快速發送
          </p>
        </div>
      </div>

    </div>
  );
};

export default StockAnalysisApp;