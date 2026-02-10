import React, { useState } from "react";
import { Scenario, SimulationLog, ViewOptions, MapData } from "../types";
import {
  Play,
  RotateCcw,
  Terminal,
  Gauge,
  Loader2,
  Radar,
  Activity,
  Eye,
  ChevronDown,
  Brain,
  MapPin,
  Search,
  Globe,
  LayoutGrid,
  FileText,
  X,
  Keyboard,
  Zap,
  AlertTriangle,
} from "lucide-react";
import { TooltipWithShortcut } from "./Tooltip";
import { KEYBOARD_SHORTCUTS } from "../hooks/useKeyboardShortcuts";
import LocationSelector, { SelectedLocation } from "./LocationSelector";

interface ControlPanelProps {
  scenario: Scenario;
  setScenario: (s: Scenario) => void;
  isRunning: boolean;
  isProcessingAI?: boolean;
  onStart: () => void;
  onReset: () => void;
  logs: SimulationLog[];
  hasApiKey: boolean;
  speed: number;
  setSpeed: (speed: number) => void;
  viewOptions: ViewOptions;
  setViewOptions: React.Dispatch<React.SetStateAction<ViewOptions>>;
  mapData?: MapData | null;
  onLocationSearch?: (location: string) => void;
  onRealWorldLocationSelect?: (
    location: SelectedLocation,
    comparisonMode: boolean
  ) => void;
  report?: string | null;
  isAnalyzing?: boolean;
  onAnalyze?: () => void;
  onClearReport?: () => void;
}

const ControlPanel: React.FC<ControlPanelProps> = ({
  scenario,
  setScenario,
  isRunning,
  isProcessingAI,
  onStart,
  onReset,
  logs,
  hasApiKey,
  speed,
  setSpeed,
  viewOptions,
  setViewOptions,
  mapData,
  onLocationSearch,
  onRealWorldLocationSelect,
  report,
  isAnalyzing,
  onAnalyze,
  onClearReport,
}) => {
  const [locationInput, setLocationInput] = useState("");
  const [comparisonMode, setComparisonMode] = useState(false);
  const [activeTab, setActiveTab] = useState<"SIM" | "REAL" | "LOCATION">(
    "SIM"
  );

  const isRealWorld = scenario === Scenario.REAL_WORLD;
  const isLocationBased =
    scenario === Scenario.REAL_WORLD_LOCATION_AI ||
    scenario === Scenario.REAL_WORLD_LOCATION_NO_AI;

  const toggleOption = (key: keyof ViewOptions) => {
    setViewOptions((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (onLocationSearch && locationInput.trim()) {
      onLocationSearch(locationInput);
    }
  };

  const handleTabChange = (mode: "SIM" | "REAL" | "LOCATION") => {
    if (isRunning) return; // Prevent switching while running
    setActiveTab(mode);
    if (mode === "REAL") {
      setScenario(Scenario.REAL_WORLD);
    } else if (mode === "LOCATION") {
      // Will be set when location is selected
    } else {
      setScenario(Scenario.NO_COMM_2_CARS);
    }
  };

  const handleLocationSelect = (location: SelectedLocation) => {
    if (onRealWorldLocationSelect) {
      onRealWorldLocationSelect(location, comparisonMode);
    }
  };

  return (
    <div className="flex flex-col h-full gap-4 min-h-0 relative">
      {/* Report Modal */}
      {report && (
        <div className="absolute inset-0 z-50 bg-slate-900/95 backdrop-blur-sm rounded-2xl flex flex-col p-4 animate-in fade-in zoom-in-95 duration-200 border border-indigo-500/30">
          <div className="flex justify-between items-center mb-4 border-b border-slate-800 pb-2">
            <div className="flex items-center gap-2 text-indigo-400">
              <Brain size={18} />
              <h3 className="font-bold text-sm">Safety Analysis Report</h3>
            </div>
            <button
              onClick={onClearReport}
              className="p-1 hover:bg-slate-800 rounded-full text-slate-400"
            >
              <X size={16} />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto custom-scrollbar pr-2">
            <div className="prose prose-invert prose-xs max-w-none text-slate-300">
              {report.split("\n").map((line, i) => (
                <div
                  key={i}
                  className={`mb-1 ${
                    line.startsWith("#") ? "text-indigo-300 font-bold mt-2" : ""
                  } ${
                    line.includes("CRITICAL") ? "text-red-400 font-bold" : ""
                  }`}
                >
                  {line.replace(/^#+\s/, "")}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Configuration Card */}
      <div className="bg-slate-900/80 backdrop-blur border border-slate-800 p-4 rounded-2xl flex flex-col gap-4 shadow-xl shrink-0">
        <div className="flex items-center gap-2 mb-1">
          <div className="p-1.5 bg-indigo-500/20 rounded text-indigo-400">
            <Terminal size={18} />
          </div>
          <h2 className="text-base font-semibold text-white">
            Simulation Config
          </h2>
        </div>

        {/* Mode Tabs */}
        <div className="flex space-x-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
          <button
            onClick={() => handleTabChange("SIM")}
            disabled={isRunning}
            className={`flex-1 flex items-center justify-center gap-1.5 py-2 text-[10px] font-bold rounded-md transition-all ${
              activeTab === "SIM" && !isLocationBased
                ? "bg-indigo-600 text-white shadow-lg shadow-indigo-500/20"
                : "text-slate-500 hover:text-slate-300 hover:bg-slate-900"
            } disabled:opacity-50`}
          >
            <LayoutGrid size={12} /> Standard
          </button>
          <button
            onClick={() => handleTabChange("LOCATION")}
            disabled={isRunning}
            className={`flex-1 flex items-center justify-center gap-1.5 py-2 text-[10px] font-bold rounded-md transition-all ${
              activeTab === "LOCATION" || isLocationBased
                ? "bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-lg shadow-emerald-500/20"
                : "text-slate-500 hover:text-slate-300 hover:bg-slate-900"
            } disabled:opacity-50`}
          >
            <MapPin size={12} /> Location
          </button>
          <button
            onClick={() => handleTabChange("REAL")}
            disabled={isRunning}
            className={`flex-1 flex items-center justify-center gap-1.5 py-2 text-[10px] font-bold rounded-md transition-all ${
              activeTab === "REAL" && isRealWorld
                ? "bg-indigo-600 text-white shadow-lg shadow-indigo-500/20"
                : "text-slate-500 hover:text-slate-300 hover:bg-slate-900"
            } disabled:opacity-50`}
          >
            <Globe size={12} /> AI Search
          </button>
        </div>

        {/* Dynamic Content based on Tab */}
        {activeTab === "SIM" && !isLocationBased ? (
          <div className="flex flex-col gap-2 animate-in fade-in zoom-in-95 duration-200">
            <label className="text-[10px] uppercase font-bold text-slate-500 tracking-wider">
              Select Scenario
            </label>
            <div className="relative">
              <select
                value={scenario}
                onChange={(e) => setScenario(e.target.value as Scenario)}
                disabled={isRunning}
                className="w-full bg-slate-950 border border-slate-700 text-slate-200 text-xs rounded-lg p-2.5 pr-8 appearance-none focus:ring-2 focus:ring-indigo-500/50 outline-none disabled:opacity-50 disabled:cursor-not-allowed font-medium"
              >
                <optgroup label="🚦 Intersection - Collision vs Avoidance">
                  <option value={Scenario.NO_COMM_2_CARS}>
                    ⚠️ NO Intent: 2 Cars → Collision
                  </option>
                  <option value={Scenario.WITH_AI_2_CARS}>
                    ✅ WITH Intent: 2 Cars → Avoidance
                  </option>
                  <option value={Scenario.NO_COMM_4_CARS}>
                    ⚠️ NO Intent: 4 Cars → Collision
                  </option>
                  <option value={Scenario.WITH_AI_4_CARS}>
                    ✅ WITH Intent: 4 Cars → Avoidance
                  </option>
                </optgroup>
                <optgroup label="🛣️ Merge - Key Demo Scenarios">
                  <option value={Scenario.MERGE_NO_INTENT}>
                    ⚠️ Merge: NO Intention → COLLISION
                  </option>
                  <option value={Scenario.MERGE_WITH_INTENT}>
                    ✅ Merge: WITH Intention → SAFE
                  </option>
                </optgroup>
                <optgroup label="🔧 Edge Cases">
                  <option value={Scenario.AI_VS_JAYWALKER}>
                    VRU: Jaywalker Detection
                  </option>
                  <option value={Scenario.AI_VS_HUMAN_DRIVER}>
                    Human: Aggressive Driver
                  </option>
                </optgroup>
                <optgroup label="🛤️ Other Road Types">
                  <option value={Scenario.HIGHWAY_OVERTAKE}>
                    Highway: AI Overtake
                  </option>
                  <option value={Scenario.T_JUNCTION_NO_AI}>
                    ⚠️ T-Junction: NO Intent → Collision
                  </option>
                  <option value={Scenario.T_JUNCTION_WITH_AI}>
                    ✅ T-Junction: WITH Intent → Safe
                  </option>
                </optgroup>
              </select>
              <ChevronDown
                size={14}
                className="absolute right-3 top-3 text-slate-500 pointer-events-none"
              />
            </div>

            {/* Scenario Description Panel */}
            <div
              className={`p-2.5 rounded-lg border text-[10px] ${
                scenario.includes("NO_COMM") ||
                scenario === Scenario.MERGE_NO_INTENT ||
                scenario === Scenario.T_JUNCTION_NO_AI
                  ? "bg-red-500/10 border-red-500/30"
                  : scenario.includes("AI") ||
                    scenario === Scenario.MERGE_WITH_INTENT ||
                    scenario === Scenario.T_JUNCTION_WITH_AI
                  ? "bg-emerald-500/10 border-emerald-500/30"
                  : "bg-slate-800/50 border-slate-700"
              }`}
            >
              {(scenario === Scenario.NO_COMM_2_CARS ||
                scenario === Scenario.NO_COMM_4_CARS) && (
                <div className="text-red-300">
                  <span className="font-bold">⚠️ NO INTENTION SHARING:</span>{" "}
                  Vehicles don't communicate. They proceed blindly through the
                  intersection → <span className="font-bold">COLLISION</span>
                </div>
              )}
              {(scenario === Scenario.WITH_AI_2_CARS ||
                scenario === Scenario.WITH_AI_4_CARS) && (
                <div className="text-emerald-300">
                  <span className="font-bold">✅ WITH INTENTION SHARING:</span>{" "}
                  AI vehicles broadcast their intentions and coordinate →{" "}
                  <span className="font-bold">SAFE PASSAGE</span>
                </div>
              )}
              {scenario === Scenario.MERGE_NO_INTENT && (
                <div className="text-red-300">
                  <span className="font-bold">⚠️ NO BROADCAST:</span> Merging
                  car doesn't share intent. Other car is unaware →{" "}
                  <span className="font-bold">COLLISION</span>
                </div>
              )}
              {scenario === Scenario.MERGE_WITH_INTENT && (
                <div className="text-emerald-300">
                  <span className="font-bold">✅ WITH BROADCAST:</span> Merging
                  car shares intent BEFORE merging. Other car creates gap →{" "}
                  <span className="font-bold">SAFE MERGE</span>
                </div>
              )}
              {scenario === Scenario.AI_VS_JAYWALKER && (
                <div className="text-blue-300">
                  <span className="font-bold">🚶 VRU DETECTION:</span> AI
                  detects pedestrian crossing and applies emergency braking to
                  avoid collision.
                </div>
              )}
              {scenario === Scenario.AI_VS_HUMAN_DRIVER && (
                <div className="text-amber-300">
                  <span className="font-bold">🚗 MIXED TRAFFIC:</span> AI
                  vehicle vs human driver who may violate traffic rules. AI must
                  adapt to avoid collision.
                </div>
              )}
              {scenario === Scenario.HIGHWAY_OVERTAKE && (
                <div className="text-blue-300">
                  <span className="font-bold">🛣️ HIGHWAY:</span> AI coordinates
                  safe overtaking maneuver using intention sharing between
                  vehicles.
                </div>
              )}
              {scenario === Scenario.T_JUNCTION_MERGE && (
                <div className="text-blue-300">
                  <span className="font-bold">🔀 T-JUNCTION:</span> AI
                  coordinates merge from stem road onto main road using traffic
                  signals and V2V communication.
                </div>
              )}
              {scenario === Scenario.T_JUNCTION_NO_AI && (
                <div className="text-red-300">
                  <span className="font-bold">⚠️ NO INTENTION SHARING:</span>{" "}
                  Car from stem road merges without communicating. Main road car
                  is unaware → <span className="font-bold">COLLISION</span>
                </div>
              )}
              {scenario === Scenario.T_JUNCTION_WITH_AI && (
                <div className="text-emerald-300">
                  <span className="font-bold">✅ WITH INTENTION SHARING:</span>{" "}
                  Cars share merge intentions and coordinate. Main road car
                  yields → <span className="font-bold">SAFE MERGE</span>
                </div>
              )}
            </div>
          </div>
        ) : activeTab === "LOCATION" || isLocationBased ? (
          <div className="flex flex-col gap-2 animate-in fade-in zoom-in-95 duration-200">
            {/* Location Selector Component */}
            <LocationSelector
              onLocationSelect={handleLocationSelect}
              onComparisonModeChange={setComparisonMode}
              comparisonMode={comparisonMode}
              disabled={isRunning}
            />

            {/* Current Mode Indicator */}
            {isLocationBased && (
              <div
                className={`p-2 rounded-lg border ${
                  scenario === Scenario.REAL_WORLD_LOCATION_AI
                    ? "bg-emerald-500/10 border-emerald-500/30"
                    : "bg-orange-500/10 border-orange-500/30"
                }`}
              >
                <div className="flex items-center gap-2">
                  {scenario === Scenario.REAL_WORLD_LOCATION_AI ? (
                    <>
                      <Zap size={14} className="text-emerald-400" />
                      <div>
                        <div className="text-[10px] font-bold text-emerald-400">
                          AI MODE ACTIVE
                        </div>
                        <div className="text-[9px] text-slate-400">
                          Vehicles communicate to avoid collisions
                        </div>
                      </div>
                    </>
                  ) : (
                    <>
                      <AlertTriangle size={14} className="text-orange-400" />
                      <div>
                        <div className="text-[10px] font-bold text-orange-400">
                          NON-AI MODE
                        </div>
                        <div className="text-[9px] text-slate-400">
                          Vehicles operate independently - collisions expected
                        </div>
                      </div>
                    </>
                  )}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-2 animate-in fade-in zoom-in-95 duration-200">
            <label className="text-[10px] uppercase font-bold text-slate-500 tracking-wider flex items-center gap-1">
              <MapPin size={10} /> AI-Powered Location Search
            </label>
            <form onSubmit={handleSearchSubmit} className="flex gap-2">
              <input
                type="text"
                value={locationInput}
                onChange={(e) => setLocationInput(e.target.value)}
                placeholder="e.g. Times Square, NYC"
                className="flex-1 bg-slate-950 border border-slate-700 text-slate-200 text-xs rounded-lg p-2 focus:ring-2 focus:ring-indigo-500/50 outline-none placeholder:text-slate-600"
              />
              <button
                type="submit"
                disabled={isProcessingAI || !locationInput}
                className="bg-indigo-600 hover:bg-indigo-500 text-white p-2 rounded-lg transition-colors disabled:opacity-50 flex items-center justify-center min-w-[32px]"
              >
                {isProcessingAI ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <Search size={14} />
                )}
              </button>
            </form>
            {mapData ? (
              <div className="text-[9px] bg-slate-800/50 p-2 rounded border border-slate-700 text-slate-400 mt-1">
                <div className="flex justify-between mb-1">
                  <span className="font-bold text-indigo-400">
                    {mapData.detectedLayout}
                  </span>
                  <span className="text-slate-500">
                    Speed: {mapData.recommendedSpeed}x
                  </span>
                </div>
                <p className="line-clamp-2">{mapData.description}</p>
              </div>
            ) : (
              <div className="text-[9px] text-slate-600 italic p-1">
                Enter any location to generate a scenario using AI analysis.
              </div>
            )}
          </div>
        )}

        {/* View Options */}
        <div className="flex flex-col gap-2 mt-2">
          <label className="text-[10px] uppercase font-bold text-slate-500 tracking-wider">
            Debug Layers
          </label>
          <div className="grid grid-cols-3 gap-1">
            <TooltipWithShortcut
              label="Show LIDAR sensor connections between vehicles"
              shortcut="D"
            >
              <button
                onClick={() => toggleOption("showSensors")}
                className={`p-2 rounded border flex flex-col items-center gap-1 transition-colors w-full ${
                  viewOptions.showSensors
                    ? "bg-indigo-500/20 border-indigo-500/50 text-indigo-300"
                    : "bg-slate-800 border-slate-700 text-slate-500"
                }`}
              >
                <Radar size={14} />
                <span className="text-[9px] font-bold">LIDAR</span>
              </button>
            </TooltipWithShortcut>
            <TooltipWithShortcut
              label="Show velocity vectors for each vehicle"
              shortcut="V"
            >
              <button
                onClick={() => toggleOption("showVectors")}
                className={`p-2 rounded border flex flex-col items-center gap-1 transition-colors w-full ${
                  viewOptions.showVectors
                    ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-300"
                    : "bg-slate-800 border-slate-700 text-slate-500"
                }`}
              >
                <Activity size={14} />
                <span className="text-[9px] font-bold">VECTORS</span>
              </button>
            </TooltipWithShortcut>
            <TooltipWithShortcut
              label="Show safety radius around vehicles"
              shortcut="S"
            >
              <button
                onClick={() => toggleOption("showSafetyRadius")}
                className={`p-2 rounded border flex flex-col items-center gap-1 transition-colors w-full ${
                  viewOptions.showSafetyRadius
                    ? "bg-rose-500/20 border-rose-500/50 text-rose-300"
                    : "bg-slate-800 border-slate-700 text-slate-500"
                }`}
              >
                <Eye size={14} />
                <span className="text-[9px] font-bold">SAFETY</span>
              </button>
            </TooltipWithShortcut>
          </div>
        </div>

        {/* Speed Control */}
        <div className="bg-slate-950/50 p-2 rounded-xl border border-slate-800 flex items-center justify-between">
          <TooltipWithShortcut
            label="Simulation speed multiplier"
            shortcut="1-4"
          >
            <div className="flex items-center gap-2 text-slate-400 text-xs font-medium cursor-help">
              <Gauge size={14} />
              <span>SPEED</span>
            </div>
          </TooltipWithShortcut>
          <div className="flex bg-slate-800 rounded-lg p-0.5">
            {[1, 2, 5, 10].map((s) => (
              <button
                key={s}
                onClick={() => setSpeed(s)}
                className={`px-2 py-0.5 rounded-md text-[10px] font-bold transition-all ${
                  speed === s
                    ? "bg-indigo-500 text-white shadow-lg shadow-indigo-500/25"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-700"
                }`}
              >
                {s}x
              </button>
            ))}
          </div>
        </div>

        {/* Action Buttons */}
        <div className="grid grid-cols-2 gap-2 mt-1">
          {!isRunning ? (
            <button
              onClick={onStart}
              disabled={
                scenario.includes("AI") &&
                !hasApiKey &&
                !scenario.includes("HIGHWAY") &&
                !scenario.includes("T_JUNCTION") &&
                !scenario.includes("REAL_WORLD")
              }
              className="flex items-center justify-center gap-2 bg-indigo-600 hover:bg-indigo-500 text-white py-2.5 rounded-xl text-sm font-semibold transition-all shadow-lg shadow-indigo-500/20 active:scale-[0.98] disabled:opacity-50 disabled:grayscale"
            >
              <Play size={16} fill="currentColor" /> Initialize
            </button>
          ) : (
            <button
              onClick={onReset}
              className="flex items-center justify-center gap-2 bg-red-500/10 hover:bg-red-500/20 text-red-400 border border-red-500/50 py-2.5 rounded-xl text-sm font-semibold transition-all"
            >
              <RotateCcw size={16} /> Stop
            </button>
          )}

          <button
            onClick={onReset}
            disabled={!isRunning && logs.length === 0}
            className="flex items-center justify-center gap-2 bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 py-2.5 rounded-xl text-sm font-semibold transition-all disabled:opacity-50"
          >
            <RotateCcw size={16} /> Reset
          </button>
        </div>

        {/* Analysis Button */}
        {onAnalyze && logs.length > 0 && !isRunning && (
          <button
            onClick={onAnalyze}
            disabled={isAnalyzing}
            className="w-full flex items-center justify-center gap-2 bg-emerald-600/20 hover:bg-emerald-600/30 text-emerald-400 border border-emerald-500/30 py-2 rounded-xl text-xs font-semibold transition-all disabled:opacity-50"
          >
            {isAnalyzing ? (
              <Loader2 size={14} className="animate-spin" />
            ) : (
              <FileText size={14} />
            )}
            Analyze Report
          </button>
        )}

        {!hasApiKey &&
          (scenario.includes("AI") ||
            scenario.includes("HIGHWAY") ||
            scenario.includes("T_JUNCTION") ||
            scenario.includes("REAL_WORLD")) && (
            <div className="text-[10px] text-amber-400 bg-amber-400/10 border border-amber-400/20 p-1.5 rounded text-center">
              ⚠ API Key required for Autonomous Scenarios
            </div>
          )}
      </div>

      {/* Logs Terminal */}
      <div className="flex-1 bg-slate-950 rounded-2xl border border-slate-800 overflow-hidden flex flex-col shadow-inner min-h-[250px] lg:min-h-0">
        <div className="bg-slate-900/50 border-b border-slate-800 p-3 flex justify-between items-center shrink-0">
          <span className="text-[10px] font-mono font-bold text-slate-500 uppercase tracking-widest flex items-center gap-2">
            System Events
            {isProcessingAI && (
              <Loader2 size={10} className="animate-spin text-emerald-400" />
            )}
          </span>
          <div className="flex gap-1.5">
            <div className="w-2 h-2 rounded-full bg-slate-700"></div>
            <div className="w-2 h-2 rounded-full bg-slate-700"></div>
            <div className="w-2 h-2 rounded-full bg-slate-700"></div>
          </div>
        </div>
        <div
          className="flex-1 p-3 overflow-y-auto font-mono text-xs space-y-2 custom-scrollbar"
          ref={(el) => {
            if (el) el.scrollTop = el.scrollHeight;
          }}
        >
          {logs.length === 0 && (
            <div className="h-full flex flex-col items-center justify-center text-slate-600 space-y-2 opacity-50">
              <Terminal size={20} />
              <p className="text-[10px]">Ready for instructions...</p>
            </div>
          )}
          {logs.map((log, i) => {
            const isAI = log.source === "AI";
            if (isAI) {
              return (
                <div
                  key={i}
                  className="animate-in fade-in slide-in-from-left-2 duration-300 my-2"
                >
                  <div className="bg-emerald-900/20 border border-emerald-500/30 rounded-lg p-2.5 shadow-lg shadow-emerald-900/10 relative overflow-hidden group">
                    {/* Glowing Effect */}
                    <div className="absolute top-0 right-0 w-20 h-20 bg-emerald-500/5 rounded-full blur-2xl -mr-10 -mt-10 pointer-events-none"></div>

                    {/* AI Header */}
                    <div className="flex items-center gap-2 mb-1.5 pb-1.5 border-b border-emerald-500/10">
                      <div className="p-1 bg-emerald-500/20 rounded-md ring-1 ring-emerald-500/30">
                        <Brain size={12} className="text-emerald-400" />
                      </div>
                      <span className="font-bold text-emerald-400 uppercase tracking-wider text-[9px]">
                        AI Reasoning
                      </span>
                      <span className="ml-auto text-[9px] text-emerald-600/60 font-mono">
                        {log.timestamp}
                      </span>
                    </div>

                    {/* Log Message */}
                    <div className="text-emerald-100 pl-1 text-[10px] font-bold leading-relaxed tracking-wide drop-shadow-sm">
                      {log.message}
                    </div>
                  </div>
                </div>
              );
            }
            return (
              <div
                key={i}
                className="flex gap-2 animate-in fade-in slide-in-from-left-2 duration-300 items-start py-0.5"
              >
                <span className="text-slate-600 shrink-0 select-none text-[9px] pt-[2px]">
                  {log.timestamp}
                </span>
                <span
                  className={`break-words leading-snug text-[10px] ${
                    log.source === "SYSTEM" ? "text-blue-300" : "text-slate-300"
                  }`}
                >
                  {log.message}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export default ControlPanel;
