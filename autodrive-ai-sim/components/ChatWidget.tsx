import React, { useState, useRef, useEffect } from 'react';
import { MessageSquare, X, Send, Bot, User, Minimize2, ChevronUp } from 'lucide-react';
import { getChatResponse } from '../services/geminiService';
import { CarState, SimulationLog, Scenario, TrafficLightPhase } from '../types';

interface ChatWidgetProps {
  contextData: {
    scenario: Scenario;
    cars: CarState[];
    trafficLight: TrafficLightPhase;
    logs: SimulationLog[];
  };
  hasApiKey: boolean;
}

interface Message {
  role: 'user' | 'model';
  text: string;
}

const ChatWidget: React.FC<ChatWidgetProps> = ({ contextData, hasApiKey }) => {
  const [isOpen, setIsOpen] = useState(false);
  const [isMinimized, setIsMinimized] = useState(false);
  const [messages, setMessages] = useState<Message[]>([
    { role: 'model', text: 'Hello! I am your AutoDrive AI Assistant. Ask me anything about the current simulation or autonomous driving.' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isOpen]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;
    
    if (!hasApiKey) {
        setMessages(prev => [...prev, { role: 'model', text: 'Please configure your API Key to use the AI Assistant.' }]);
        return;
    }

    const userMsg = input;
    setInput('');
    setMessages(prev => [...prev, { role: 'user', text: userMsg }]);
    setIsLoading(true);

    try {
      const response = await getChatResponse(userMsg, messages, contextData);
      setMessages(prev => [...prev, { role: 'model', text: response }]);
    } catch (error) {
      setMessages(prev => [...prev, { role: 'model', text: 'Sorry, I encountered an error.' }]);
    } finally {
      setIsLoading(false);
    }
  };

  if (!isOpen) {
    return (
      <button 
        onClick={() => setIsOpen(true)}
        className="fixed bottom-6 right-6 w-14 h-14 bg-indigo-600 hover:bg-indigo-500 rounded-full flex items-center justify-center shadow-lg shadow-indigo-500/30 transition-all hover:scale-105 z-50 text-white"
      >
        <MessageSquare size={24} fill="currentColor" />
      </button>
    );
  }

  if (isMinimized) {
    return (
        <div className="fixed bottom-6 right-6 w-72 bg-slate-900 border border-slate-700 rounded-t-xl shadow-2xl z-50 flex items-center justify-between p-3 cursor-pointer hover:bg-slate-800 transition-colors"
             onClick={() => setIsMinimized(false)}>
            <div className="flex items-center gap-2 text-white font-bold text-sm">
                <Bot size={18} className="text-indigo-400" />
                AI Assistant
            </div>
            <div className="flex items-center gap-2">
                <ChevronUp size={16} className="text-slate-400" />
                <X size={16} className="text-slate-400 hover:text-white" onClick={(e) => { e.stopPropagation(); setIsOpen(false); }} />
            </div>
        </div>
    );
  }

  return (
    <div className="fixed bottom-6 right-6 w-80 md:w-96 h-[500px] max-h-[80vh] bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl z-50 flex flex-col animate-in slide-in-from-bottom-5 duration-200">
      {/* Header */}
      <div className="p-3 border-b border-slate-700 flex justify-between items-center bg-slate-800/50 rounded-t-2xl">
        <div className="flex items-center gap-2 text-white font-bold">
          <div className="p-1.5 bg-indigo-500/20 rounded-md">
            <Bot size={18} className="text-indigo-400" />
          </div>
          <span>AI Assistant</span>
        </div>
        <div className="flex items-center gap-1">
          <button onClick={() => setIsMinimized(true)} className="p-1.5 hover:bg-slate-700 rounded text-slate-400 hover:text-white">
            <Minimize2 size={16} />
          </button>
          <button onClick={() => setIsOpen(false)} className="p-1.5 hover:bg-slate-700 rounded text-slate-400 hover:text-white">
            <X size={16} />
          </button>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 custom-scrollbar bg-slate-950/50">
        {messages.map((msg, idx) => (
          <div key={idx} className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            {msg.role === 'model' && (
              <div className="w-8 h-8 rounded-full bg-indigo-900/50 flex items-center justify-center shrink-0 border border-indigo-500/20">
                <Bot size={14} className="text-indigo-400" />
              </div>
            )}
            <div className={`max-w-[80%] p-3 rounded-2xl text-xs leading-relaxed ${
              msg.role === 'user' 
                ? 'bg-indigo-600 text-white rounded-br-none' 
                : 'bg-slate-800 text-slate-200 rounded-bl-none border border-slate-700'
            }`}>
              {msg.text}
            </div>
            {msg.role === 'user' && (
              <div className="w-8 h-8 rounded-full bg-slate-700 flex items-center justify-center shrink-0">
                <User size={14} className="text-slate-300" />
              </div>
            )}
          </div>
        ))}
        {isLoading && (
          <div className="flex gap-3 justify-start">
             <div className="w-8 h-8 rounded-full bg-indigo-900/50 flex items-center justify-center shrink-0 border border-indigo-500/20">
                <Bot size={14} className="text-indigo-400" />
              </div>
              <div className="bg-slate-800 p-3 rounded-2xl rounded-bl-none border border-slate-700 flex items-center gap-1">
                  <div className="w-1.5 h-1.5 bg-slate-500 rounded-full animate-bounce [animation-delay:-0.3s]"></div>
                  <div className="w-1.5 h-1.5 bg-slate-500 rounded-full animate-bounce [animation-delay:-0.15s]"></div>
                  <div className="w-1.5 h-1.5 bg-slate-500 rounded-full animate-bounce"></div>
              </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <form onSubmit={handleSubmit} className="p-3 border-t border-slate-700 bg-slate-900 rounded-b-2xl flex gap-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about the simulation..."
          className="flex-1 bg-slate-800 border border-slate-600 text-slate-200 text-sm rounded-lg px-3 py-2 focus:ring-2 focus:ring-indigo-500/50 outline-none placeholder:text-slate-500"
        />
        <button 
          type="submit" 
          disabled={!input.trim() || isLoading}
          className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white p-2 rounded-lg transition-colors"
        >
          <Send size={18} />
        </button>
      </form>
    </div>
  );
};

export default ChatWidget;
