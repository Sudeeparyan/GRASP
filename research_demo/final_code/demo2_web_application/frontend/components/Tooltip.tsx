import React, { useState, useRef, useEffect, ReactNode } from "react";

interface TooltipProps {
  content: string | ReactNode;
  children: ReactNode;
  position?: "top" | "bottom" | "left" | "right";
  delay?: number;
}

export const Tooltip: React.FC<TooltipProps> = ({
  content,
  children,
  position = "top",
  delay = 300,
}) => {
  const [isVisible, setIsVisible] = useState(false);
  const [coords, setCoords] = useState({ x: 0, y: 0 });
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);
  const triggerRef = useRef<HTMLDivElement>(null);

  const showTooltip = () => {
    timeoutRef.current = setTimeout(() => {
      if (triggerRef.current) {
        const rect = triggerRef.current.getBoundingClientRect();
        let x = 0;
        let y = 0;

        switch (position) {
          case "top":
            x = rect.left + rect.width / 2;
            y = rect.top;
            break;
          case "bottom":
            x = rect.left + rect.width / 2;
            y = rect.bottom;
            break;
          case "left":
            x = rect.left;
            y = rect.top + rect.height / 2;
            break;
          case "right":
            x = rect.right;
            y = rect.top + rect.height / 2;
            break;
        }

        setCoords({ x, y });
      }
      setIsVisible(true);
    }, delay);
  };

  const hideTooltip = () => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
    }
    setIsVisible(false);
  };

  useEffect(() => {
    return () => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, []);

  const positionClasses = {
    top: "-translate-x-1/2 -translate-y-full -mt-2",
    bottom: "-translate-x-1/2 translate-y-0 mt-2",
    left: "-translate-x-full -translate-y-1/2 -ml-2",
    right: "translate-x-0 -translate-y-1/2 ml-2",
  };

  const arrowClasses = {
    top: "top-full left-1/2 -translate-x-1/2 border-t-slate-800 border-x-transparent border-b-transparent",
    bottom:
      "bottom-full left-1/2 -translate-x-1/2 border-b-slate-800 border-x-transparent border-t-transparent",
    left: "left-full top-1/2 -translate-y-1/2 border-l-slate-800 border-y-transparent border-r-transparent",
    right:
      "right-full top-1/2 -translate-y-1/2 border-r-slate-800 border-y-transparent border-l-transparent",
  };

  return (
    <div
      ref={triggerRef}
      onMouseEnter={showTooltip}
      onMouseLeave={hideTooltip}
      onFocus={showTooltip}
      onBlur={hideTooltip}
      className="inline-block"
    >
      {children}
      {isVisible && (
        <div
          className={`fixed z-[100] pointer-events-none ${positionClasses[position]}`}
          style={{ left: coords.x, top: coords.y }}
        >
          <div className="relative bg-slate-800 text-slate-200 text-xs px-2.5 py-1.5 rounded-lg shadow-lg border border-slate-700 whitespace-nowrap animate-in fade-in zoom-in-95 duration-150">
            {content}
            <div
              className={`absolute w-0 h-0 border-4 ${arrowClasses[position]}`}
            />
          </div>
        </div>
      )}
    </div>
  );
};

// Keyboard shortcut badge component
interface KbdProps {
  children: ReactNode;
}

export const Kbd: React.FC<KbdProps> = ({ children }) => {
  return (
    <kbd className="px-1.5 py-0.5 bg-slate-700 rounded border border-slate-600 text-[10px] font-mono text-slate-300 shadow-sm">
      {children}
    </kbd>
  );
};

// Combined tooltip with keyboard shortcut
interface TooltipWithShortcutProps {
  label: string;
  shortcut?: string;
  children: ReactNode;
  position?: "top" | "bottom" | "left" | "right";
}

export const TooltipWithShortcut: React.FC<TooltipWithShortcutProps> = ({
  label,
  shortcut,
  children,
  position = "top",
}) => {
  return (
    <Tooltip
      position={position}
      content={
        <div className="flex items-center gap-2">
          <span>{label}</span>
          {shortcut && <Kbd>{shortcut}</Kbd>}
        </div>
      }
    >
      {children}
    </Tooltip>
  );
};

export default Tooltip;
