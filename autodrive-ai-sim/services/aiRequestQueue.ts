/**
 * AI Request Queue with Retry Logic
 * Manages API calls with exponential backoff and request deduplication
 */

interface QueuedRequest<T> {
  id: string;
  execute: () => Promise<T>;
  resolve: (value: T) => void;
  reject: (error: Error) => void;
  retries: number;
  maxRetries: number;
}

interface RetryConfig {
  maxRetries: number;
  baseDelay: number;
  maxDelay: number;
  backoffMultiplier: number;
}

const DEFAULT_RETRY_CONFIG: RetryConfig = {
  maxRetries: 3,
  baseDelay: 1000,
  maxDelay: 10000,
  backoffMultiplier: 2,
};

class AIRequestQueue {
  private queue: QueuedRequest<unknown>[] = [];
  private processing = false;
  private config: RetryConfig;
  private pendingRequests = new Map<string, Promise<unknown>>();

  constructor(config: Partial<RetryConfig> = {}) {
    this.config = { ...DEFAULT_RETRY_CONFIG, ...config };
  }

  /**
   * Add a request to the queue with deduplication
   * If a request with the same key is already pending, return its promise
   */
  async enqueue<T>(key: string, execute: () => Promise<T>): Promise<T> {
    // Check for existing pending request with same key
    const existing = this.pendingRequests.get(key);
    if (existing) {
      return existing as Promise<T>;
    }

    // Create new request promise
    const promise = new Promise<T>((resolve, reject) => {
      this.queue.push({
        id: key,
        execute: execute as () => Promise<unknown>,
        resolve: resolve as (value: unknown) => void,
        reject,
        retries: 0,
        maxRetries: this.config.maxRetries,
      });
    });

    this.pendingRequests.set(key, promise);
    
    // Clean up pending request when done
    promise.finally(() => {
      this.pendingRequests.delete(key);
    });

    // Start processing if not already
    this.processQueue();

    return promise;
  }

  private async processQueue(): Promise<void> {
    if (this.processing || this.queue.length === 0) return;

    this.processing = true;

    while (this.queue.length > 0) {
      const request = this.queue.shift();
      if (!request) continue;

      try {
        const result = await this.executeWithRetry(request);
        request.resolve(result);
      } catch (error) {
        request.reject(error instanceof Error ? error : new Error(String(error)));
      }
    }

    this.processing = false;
  }

  private async executeWithRetry<T>(request: QueuedRequest<T>): Promise<T> {
    let lastError: Error | null = null;

    while (request.retries <= request.maxRetries) {
      try {
        return await request.execute() as T;
      } catch (error) {
        lastError = error instanceof Error ? error : new Error(String(error));
        request.retries++;

        if (request.retries > request.maxRetries) {
          break;
        }

        // Calculate delay with exponential backoff
        const delay = Math.min(
          this.config.baseDelay * Math.pow(this.config.backoffMultiplier, request.retries - 1),
          this.config.maxDelay
        );

        // Add jitter to prevent thundering herd
        const jitter = delay * 0.1 * Math.random();
        await this.sleep(delay + jitter);

        console.warn(`AI Request retry ${request.retries}/${request.maxRetries} for ${request.id}`);
      }
    }

    throw lastError || new Error('Request failed after retries');
  }

  private sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }

  /**
   * Clear all pending requests
   */
  clear(): void {
    this.queue.forEach(request => {
      request.reject(new Error('Queue cleared'));
    });
    this.queue = [];
    this.pendingRequests.clear();
  }

  /**
   * Get current queue size
   */
  get size(): number {
    return this.queue.length;
  }

  /**
   * Check if queue is processing
   */
  get isProcessing(): boolean {
    return this.processing;
  }
}

// Singleton instance for the app
export const aiRequestQueue = new AIRequestQueue();

// Helper function to create a cache key from request parameters
export const createCacheKey = (...args: unknown[]): string => {
  return JSON.stringify(args);
};

// Wrapper function for AI calls with queue
export async function queuedAIRequest<T>(
  key: string,
  request: () => Promise<T>
): Promise<T> {
  return aiRequestQueue.enqueue(key, request);
}

export default AIRequestQueue;
