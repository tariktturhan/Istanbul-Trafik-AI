import { useCallback, useEffect, useRef, useState, type DependencyList } from 'react';

import { ApiError } from '../services/api';

export interface AsyncState<T> {
  data: T | undefined;
  loading: boolean;
  error: string | undefined;
  reload: () => Promise<void>;
}

/**
 * Runs `task` on mount and whenever `deps` change. Keeps the last successful
 * data while reloading and ignores responses from superseded calls.
 */
export function useAsync<T>(task: () => Promise<T>, deps: DependencyList): AsyncState<T> {
  const [data, setData] = useState<T>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();
  const callId = useRef(0);
  const mounted = useRef(true);

  const run = useCallback(task, deps);

  const reload = useCallback(async () => {
    const id = ++callId.current;
    setLoading(true);
    setError(undefined);
    try {
      const result = await run();
      if (mounted.current && id === callId.current) setData(result);
    } catch (err) {
      if (!mounted.current || id !== callId.current) return;
      if (err instanceof ApiError && err.superseded) return;
      setError(err instanceof Error ? err.message : 'Beklenmeyen hata');
    } finally {
      if (mounted.current && id === callId.current) setLoading(false);
    }
  }, [run]);

  useEffect(() => {
    mounted.current = true;
    void reload();
    return () => {
      mounted.current = false;
    };
  }, [reload]);

  return { data, loading, error, reload };
}
