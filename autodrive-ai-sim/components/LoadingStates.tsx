import React from "react";
import { AlertCircle, X, RefreshCw } from "lucide-react";

interface ErrorBannerProps {
  message: string;
  onDismiss: () => void;
  onRetry?: () => void;
}

export const ErrorBanner: React.FC<ErrorBannerProps> = ({
  message,
  onDismiss,
  onRetry,
}) => {
  return (
    <div className="fixed top-20 left-1/2 -translate-x-1/2 z-50 animate-in slide-in-from-top-2 duration-300">
      <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 flex items-center gap-3 shadow-lg backdrop-blur-sm">
        <AlertCircle size={18} className="text-red-400 shrink-0" />
        <span className="text-sm text-red-200">{message}</span>
        {onRetry && (
          <button
            onClick={onRetry}
            className="p-1 hover:bg-red-500/20 rounded text-red-400 hover:text-red-300 transition-colors"
            title="Retry"
          >
            <RefreshCw size={14} />
          </button>
        )}
        <button
          onClick={onDismiss}
          className="p-1 hover:bg-red-500/20 rounded text-red-400 hover:text-red-300 transition-colors"
          title="Dismiss"
        >
          <X size={14} />
        </button>
      </div>
    </div>
  );
};

interface LoadingOverlayProps {
  message?: string;
}

export const LoadingOverlay: React.FC<LoadingOverlayProps> = ({
  message = "Loading...",
}) => {
  return (
    <div className="absolute inset-0 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center z-40 animate-in fade-in duration-200">
      <div className="flex flex-col items-center gap-3">
        <div className="relative">
          <div className="w-12 h-12 rounded-full border-2 border-indigo-500/30 border-t-indigo-500 animate-spin" />
          <div
            className="absolute inset-0 w-12 h-12 rounded-full border-2 border-transparent border-b-purple-500 animate-spin"
            style={{ animationDirection: "reverse", animationDuration: "1.5s" }}
          />
        </div>
        <span className="text-sm text-slate-400 font-medium">{message}</span>
      </div>
    </div>
  );
};

interface LoadingSkeletonProps {
  className?: string;
}

export const LoadingSkeleton: React.FC<LoadingSkeletonProps> = ({
  className = "",
}) => {
  return <div className={`animate-pulse bg-slate-800 rounded ${className}`} />;
};

// Canvas Loading Skeleton
export const CanvasLoadingSkeleton: React.FC = () => {
  return (
    <div className="w-full h-full flex items-center justify-center bg-slate-900 rounded-lg">
      <div className="flex flex-col items-center gap-4">
        <div className="w-16 h-16 relative">
          <div className="absolute inset-0 rounded-full border-4 border-slate-700" />
          <div className="absolute inset-0 rounded-full border-4 border-indigo-500 border-t-transparent animate-spin" />
        </div>
        <div className="text-sm text-slate-500">Initializing simulation...</div>
      </div>
    </div>
  );
};

// Control Panel Loading State
export const ControlPanelSkeleton: React.FC = () => {
  return (
    <div className="flex flex-col h-full gap-4 animate-pulse">
      <div className="bg-slate-900/80 border border-slate-800 p-4 rounded-2xl space-y-4">
        <div className="h-6 bg-slate-800 rounded w-1/3" />
        <div className="h-10 bg-slate-800 rounded" />
        <div className="h-10 bg-slate-800 rounded" />
        <div className="grid grid-cols-3 gap-2">
          <div className="h-14 bg-slate-800 rounded" />
          <div className="h-14 bg-slate-800 rounded" />
          <div className="h-14 bg-slate-800 rounded" />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <div className="h-10 bg-slate-800 rounded" />
          <div className="h-10 bg-slate-800 rounded" />
        </div>
      </div>
      <div className="flex-1 bg-slate-950 rounded-2xl border border-slate-800" />
    </div>
  );
};
