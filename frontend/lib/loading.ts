export type AsyncStatus = "idle" | "loading" | "success" | "error";

export interface AsyncState<T> {
  status: AsyncStatus;
  data: T | null;
  error: string | null;
  isLoading: boolean;
}

export function createInitialAsyncState<T>(initialData: T | null = null): AsyncState<T> {
  return {
    status: "idle",
    data: initialData,
    error: null,
    isLoading: false,
  };
}

export function setLoadingState<T>(prev: AsyncState<T>): AsyncState<T> {
  return {
    ...prev,
    status: "loading",
    error: null,
    isLoading: true,
  };
}

export function setSuccessState<T>(data: T): AsyncState<T> {
  return {
    status: "success",
    data,
    error: null,
    isLoading: false,
  };
}

export function setErrorState<T>(prev: AsyncState<T>, errorMessage: string): AsyncState<T> {
  return {
    ...prev,
    status: "error",
    error: errorMessage,
    isLoading: false,
  };
}
