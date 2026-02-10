import { useEffect, useCallback } from 'react';

interface KeyboardShortcutHandlers {
  onStart: () => void;
  onReset: () => void;
  onSpeedChange: (speed: number) => void;
  onToggleSensors: () => void;
  onToggleVectors: () => void;
  onToggleSafetyRadius: () => void;
  isRunning: boolean;
}

export const useKeyboardShortcuts = ({
  onStart,
  onReset,
  onSpeedChange,
  onToggleSensors,
  onToggleVectors,
  onToggleSafetyRadius,
  isRunning,
}: KeyboardShortcutHandlers) => {
  const handleKeyDown = useCallback(
    (event: KeyboardEvent) => {
      // Ignore if typing in an input field
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }

      switch (event.key.toLowerCase()) {
        // Start/Stop - Space
        case ' ':
          event.preventDefault();
          if (isRunning) {
            onReset();
          } else {
            onStart();
          }
          break;

        // Reset - R
        case 'r':
          event.preventDefault();
          onReset();
          break;

        // Speed controls - 1, 2, 3, 4
        case '1':
          event.preventDefault();
          onSpeedChange(1);
          break;
        case '2':
          event.preventDefault();
          onSpeedChange(2);
          break;
        case '3':
          event.preventDefault();
          onSpeedChange(5);
          break;
        case '4':
          event.preventDefault();
          onSpeedChange(10);
          break;

        // Debug toggles
        case 'd':
          event.preventDefault();
          onToggleSensors();
          break;
        case 'v':
          event.preventDefault();
          onToggleVectors();
          break;
        case 's':
          if (!event.ctrlKey && !event.metaKey) {
            event.preventDefault();
            onToggleSafetyRadius();
          }
          break;

        default:
          break;
      }
    },
    [isRunning, onStart, onReset, onSpeedChange, onToggleSensors, onToggleVectors, onToggleSafetyRadius]
  );

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [handleKeyDown]);
};

// Keyboard shortcut reference for UI display
export const KEYBOARD_SHORTCUTS = [
  { key: 'Space', description: 'Start / Stop simulation' },
  { key: 'R', description: 'Reset simulation' },
  { key: '1-4', description: 'Set speed (1x, 2x, 5x, 10x)' },
  { key: 'D', description: 'Toggle LIDAR sensors' },
  { key: 'V', description: 'Toggle velocity vectors' },
  { key: 'S', description: 'Toggle safety radius' },
] as const;
