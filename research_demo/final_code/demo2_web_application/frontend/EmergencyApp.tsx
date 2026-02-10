// Emergency Demo Mode App - Uses scripted JSON scenarios (no AI API calls)
// This mode is for research paper demonstrations with deterministic behavior

import React, { useCallback, useRef } from "react";
import SimulationCanvas from "./components/SimulationCanvas";
import ControlPanel from "./components/ControlPanel";
import { ErrorBanner } from "./components/LoadingStates";
import { useScriptedSimulation } from "./hooks/useScriptedSimulation";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { useResponsiveCanvas } from "./hooks/useResponsiveCanvas";

export default function EmergencyApp() {
  const {
    cars,
    scenario,
    setScenario,
    mapData,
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
    currentStep,
    totalSteps,
    outcome,
    isLoading,
    handleLocationSearch,
    handleRealWorldLocationSelect,
  } = useScriptedSimulation();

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
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-red-500 to-orange-600 flex items-center justify-center shadow-lg shadow-red-500/20">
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
                d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
              />
            </svg>
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight">
              AutoDrive <span className="text-orange-400">Emergency Demo</span>
            </h1>
            <p className="text-[10px] text-slate-500">
              Scripted Mode - No AI API Calls
            </p>
          </div>
        </div>
        <div className="flex items-center gap-4">
          {/* Progress indicator */}
          {totalSteps > 0 && (
            <div className="hidden md:flex items-center gap-2 text-xs text-slate-400">
              <span>
                Step: {currentStep}/{totalSteps}
              </span>
              <div className="w-24 h-1.5 bg-slate-700 rounded-full overflow-hidden">
                <div
                  className={`h-full transition-all duration-100 ${
                    outcome?.collision ? "bg-red-500" : "bg-emerald-500"
                  }`}
                  style={{ width: `${(currentStep / totalSteps) * 100}%` }}
                />
              </div>
            </div>
          )}

          {/* Outcome indicator */}
          {outcome && !isRunning && currentStep > 0 && (
            <div
              className={`text-xs px-2 py-1 rounded font-medium ${
                outcome.collision
                  ? "bg-red-500/20 text-red-400 border border-red-500/30"
                  : "bg-emerald-500/20 text-emerald-400 border border-emerald-500/30"
              }`}
            >
              {outcome.collision ? "💥 COLLISION" : "✅ SAFE"}
            </div>
          )}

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
                isLoading
                  ? "bg-yellow-400 animate-pulse"
                  : isRunning
                  ? "bg-emerald-400 animate-pulse"
                  : "bg-slate-600"
              }`}
            ></div>
            {isLoading ? "LOADING" : isRunning ? "RUNNING" : "IDLE"}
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
          <div className="absolute inset-0 bg-gradient-to-b from-orange-500/5 to-transparent pointer-events-none"></div>

          {/* Loading overlay */}
          {isLoading && (
            <div className="absolute inset-0 bg-slate-900/80 flex items-center justify-center z-10">
              <div className="text-center">
                <div className="w-8 h-8 border-2 border-orange-500 border-t-transparent rounded-full animate-spin mx-auto mb-2"></div>
                <p className="text-sm text-slate-400">Loading scenario...</p>
              </div>
            </div>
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
    </div>
  );
}
