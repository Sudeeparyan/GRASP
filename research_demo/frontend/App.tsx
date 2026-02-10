import React, { useCallback, useRef, useState } from "react";
import SimulationCanvas from "./components/SimulationCanvas";
import ControlPanel from "./components/ControlPanel";
import ChatWidget from "./components/ChatWidget";
import { ErrorBanner } from "./components/LoadingStates";
import { useSimulation } from "./hooks/useSimulation";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { useResponsiveCanvas } from "./hooks/useResponsiveCanvas";

export default function App() {
  const [showLogsOverlay, setShowLogsOverlay] = useState(true);
  const {
    cars,
    scenario,
    setScenario,
    mapData,
    handleLocationSearch,
    handleRealWorldLocationSelect,
    isRunning,
    isProcessingAI,
    trafficLight,
    logs,
    speed,
    setSpeed,
    viewOptions,
    setViewOptions,
    selectedCarId,
    setSelectedCarId,
    handleStart,
    handleReset,
    hasApiKey,
    report,
    isAnalyzing,
    handleAnalyze,
    clearReport,
    error,
  } = useSimulation();

  // Canvas container ref for responsive sizing
  const canvasContainerRef = useRef<HTMLDivElement>(null);
  const canvasSize = useResponsiveCanvas(canvasContainerRef);

  // Error dismiss handler
  const dismissError = useCallback(() => {
    // Error will be cleared on next action
  }, []);

  // Keyboard shortcut handlers
  const toggleSensors = useCallback(() => {
    setViewOptions((prev) => ({ ...prev, showSensors: !prev.showSensors }));
  }, [setViewOptions]);

  const toggleVectors = useCallback(() => {
    setViewOptions((prev) => ({ ...prev, showVectors: !prev.showVectors }));
  }, [setViewOptions]);

  const toggleSafetyRadius = useCallback(() => {
    setViewOptions((prev) => ({
      ...prev,
      showSafetyRadius: !prev.showSafetyRadius,
    }));
  }, [setViewOptions]);

  // Enable keyboard shortcuts
  useKeyboardShortcuts({
    onStart: handleStart,
    onReset: handleReset,
    onSpeedChange: setSpeed,
    onToggleSensors: toggleSensors,
    onToggleVectors: toggleVectors,
    onToggleSafetyRadius: toggleSafetyRadius,
    isRunning,
  });

  return (
    <div className="flex flex-col h-screen bg-slate-950 text-slate-100 font-sans overflow-hidden">
      {/* Error Banner */}
      {error && (
        <ErrorBanner
          message={error}
          onDismiss={dismissError}
          onRetry={handleReset}
        />
      )}

      {/* Header */}
      <header className="h-16 shrink-0 border-b border-slate-800 bg-slate-900/50 backdrop-blur-md px-4 lg:px-6 flex items-center justify-between z-10">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <svg
              className="w-5 h-5 text-white"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M13 10V3L4 14h7v7l9-11h-7z"
              />
            </svg>
          </div>
          <h1 className="text-xl font-bold tracking-tight">
            AutoDrive <span className="text-indigo-400">Sim</span>
          </h1>
        </div>
        <div className="flex items-center gap-4">
          <div className="hidden md:flex items-center gap-2 text-[10px] text-slate-500">
            <kbd className="px-1.5 py-0.5 bg-slate-800 rounded border border-slate-700">
              Space
            </kbd>
            <span>Start/Stop</span>
            <kbd className="px-1.5 py-0.5 bg-slate-800 rounded border border-slate-700 ml-2">
              R
            </kbd>
            <span>Reset</span>
          </div>
          <div className="text-xs text-slate-400 flex items-center gap-2 font-medium">
            <div
              className={`w-2 h-2 rounded-full ${
                isRunning ? "bg-emerald-400 animate-pulse" : "bg-slate-600"
              }`}
            ></div>
            {isRunning ? "RUNNING" : "IDLE"}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 w-full p-4 lg:p-6 grid grid-cols-1 lg:grid-cols-12 gap-4 lg:gap-6 min-h-0 overflow-y-auto lg:overflow-hidden">
        {/* Left: Canvas Area */}
        <div
          ref={canvasContainerRef}
          className="lg:col-span-9 flex flex-col h-[400px] lg:h-full bg-slate-900 rounded-2xl border border-slate-800 p-1 shadow-2xl shadow-black/50 overflow-hidden relative group"
        >
          <div className="absolute inset-0 bg-gradient-to-b from-indigo-500/5 to-transparent pointer-events-none"></div>

          {/* Logs Overlay - Left Side with Toggle */}
          {logs.length > 0 && (
            <>
              {/* Toggle Button */}
              <button
                onClick={() => setShowLogsOverlay(!showLogsOverlay)}
                className="absolute top-2 left-2 z-20 bg-slate-900/90 hover:bg-slate-800 border border-slate-700 rounded-lg px-2 py-1.5 flex items-center gap-1.5 text-xs font-mono text-slate-300 hover:text-white transition-all shadow-lg"
              >
                <div
                  className={`w-2 h-2 rounded-full ${logs.some((l) => l.source === "AI") ? "bg-emerald-400 animate-pulse" : "bg-slate-500"}`}
                ></div>
                <span>{showLogsOverlay ? "◀ Hide" : "▶ Logs"}</span>
              </button>

              {/* Logs Panel */}
              {showLogsOverlay && (
                <div
                  className="absolute left-2 bottom-2 w-64 z-10 pointer-events-auto"
                  style={{ maxHeight: "300px" }}
                >
                  <div className="bg-slate-950/80 backdrop-blur-sm rounded-lg border border-slate-700/40 shadow-xl h-full flex flex-col overflow-hidden hover:bg-slate-950/90 transition-all">
                    <div className="bg-slate-900/50 border-b border-slate-700/40 px-2 py-1 flex justify-between items-center shrink-0">
                      <span className="text-[9px] font-mono font-bold text-slate-400 uppercase tracking-wider">
                        System Events
                      </span>
                    </div>
                    <div className="flex-1 p-1.5 overflow-y-auto space-y-1 text-xs font-mono">
                      {logs.slice(-10).map((log, i) => {
                        const isAI = log.source === "AI";
                        if (isAI) {
                          return (
                            <div
                              key={i}
                              className="bg-emerald-900/25 border border-emerald-500/30 rounded-md p-1.5 shadow-md"
                            >
                              <div className="flex items-center gap-1 mb-0.5 pb-0.5 border-b border-emerald-500/15">
                                <div className="w-1 h-1 rounded-full bg-emerald-400"></div>
                                <span className="font-bold text-emerald-300 text-[9px] uppercase">
                                  AI
                                </span>
                                <span className="ml-auto text-[8px] text-emerald-600/60">
                                  {log.timestamp}
                                </span>
                              </div>
                              <div className="text-emerald-100 text-[10px] leading-snug whitespace-pre-wrap">
                                {log.message}
                              </div>
                            </div>
                          );
                        }
                        return (
                          <div
                            key={i}
                            className={`flex items-start gap-1 p-1 rounded text-[10px] ${
                              log.type === "error"
                                ? "text-red-400 bg-red-950/20"
                                : log.type === "warning"
                                  ? "text-yellow-400 bg-yellow-950/20"
                                  : log.type === "success"
                                    ? "text-emerald-400 bg-emerald-950/20"
                                    : "text-slate-400"
                            }`}
                          >
                            <span className="text-[8px] text-slate-600 shrink-0 mt-0.5">
                              {log.timestamp}
                            </span>
                            <span className="leading-snug whitespace-pre-wrap break-words">
                              {log.message}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          <div className="w-full h-full flex items-center justify-center bg-[#0f172a]">
            <SimulationCanvas
              cars={cars}
              scenarioType={scenario}
              trafficLightPhase={trafficLight}
              viewOptions={viewOptions}
              selectedCarId={selectedCarId}
              onSelectCar={setSelectedCarId}
              containerSize={canvasSize}
              mapData={mapData}
            />
          </div>
        </div>

        {/* Right: Controls */}
        <div className="lg:col-span-3 flex flex-col h-auto lg:h-full min-h-0">
          <ControlPanel
            scenario={scenario}
            setScenario={setScenario}
            isRunning={isRunning}
            isProcessingAI={isProcessingAI}
            onStart={handleStart}
            onReset={handleReset}
            logs={logs}
            hasApiKey={hasApiKey}
            speed={speed}
            setSpeed={setSpeed}
            viewOptions={viewOptions}
            setViewOptions={setViewOptions}
            mapData={mapData}
            onLocationSearch={handleLocationSearch}
            onRealWorldLocationSelect={handleRealWorldLocationSelect}
            report={report}
            isAnalyzing={isAnalyzing}
            onAnalyze={handleAnalyze}
            onClearReport={clearReport}
          />
        </div>
      </main>

      {/* AI Chatbot Overlay */}
      <ChatWidget
        contextData={{ scenario, cars, trafficLight, logs }}
        hasApiKey={hasApiKey}
      />
    </div>
  );
}
