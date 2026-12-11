"use client";

import { useCallback, useState } from "react";

import { normalizeError } from "@/lib/errors";
import {
  type AsyncState,
  createInitialAsyncState,
  setErrorState,
  setLoadingState,
  setSuccessState,
} from "@/lib/loading";

export function useAsyncAction<T>(initialData: T | null = null) {
  const [state, setState] = useState<AsyncState<T>>(() =>
    createInitialAsyncState<T>(initialData)
  );

  const run = useCallback(async (action: () => Promise<T>): Promise<T | null> => {
    setState((prev) => setLoadingState(prev));
    try {
      const result = await action();
      setState(setSuccessState(result));
      return result;
    } catch (error) {
      const normalized = normalizeError(error);
      setState((prev) => setErrorState(prev, normalized.message));
      return null;
    }
  }, []);

  return {
    ...state,
    run,
  };
}
