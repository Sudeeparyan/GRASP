import { useState, useEffect, useCallback, RefObject } from 'react';
import { CANVAS_WIDTH, CANVAS_HEIGHT, MIN_CANVAS_WIDTH, MIN_CANVAS_HEIGHT, CANVAS_ASPECT_RATIO } from '../constants';

interface ContainerSize {
  width: number;
  height: number;
  scale: number;
}

export const useResponsiveCanvas = (containerRef: RefObject<HTMLElement | null>): ContainerSize => {
  const [size, setSize] = useState<ContainerSize>({
    width: CANVAS_WIDTH,
    height: CANVAS_HEIGHT,
    scale: 1,
  });

  const calculateSize = useCallback(() => {
    if (!containerRef.current) return;

    const container = containerRef.current;
    const containerWidth = container.clientWidth;
    const containerHeight = container.clientHeight;

    // Calculate the maximum size that fits while maintaining aspect ratio
    let newWidth = containerWidth;
    let newHeight = containerWidth / CANVAS_ASPECT_RATIO;

    // If height is too tall, scale by height instead
    if (newHeight > containerHeight) {
      newHeight = containerHeight;
      newWidth = containerHeight * CANVAS_ASPECT_RATIO;
    }

    // Apply minimum constraints
    newWidth = Math.max(newWidth, MIN_CANVAS_WIDTH);
    newHeight = Math.max(newHeight, MIN_CANVAS_HEIGHT);

    // Calculate scale factor
    const scale = newWidth / CANVAS_WIDTH;

    setSize({
      width: Math.floor(newWidth),
      height: Math.floor(newHeight),
      scale,
    });
  }, [containerRef]);

  useEffect(() => {
    calculateSize();

    const resizeObserver = new ResizeObserver(() => {
      calculateSize();
    });

    if (containerRef.current) {
      resizeObserver.observe(containerRef.current);
    }

    window.addEventListener('resize', calculateSize);

    return () => {
      resizeObserver.disconnect();
      window.removeEventListener('resize', calculateSize);
    };
  }, [calculateSize, containerRef]);

  return size;
};
