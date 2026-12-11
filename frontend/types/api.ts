export interface ApiResponse<T> {
  success: boolean;
  data: T;
  request_id: string | null;
  timestamp: string;
}

export interface ApiErrorDetail {
  code: string;
  message: string;
  details?: Record<string, unknown> | unknown[] | null;
}

export interface ApiErrorResponse {
  success: false;
  error: ApiErrorDetail;
  request_id: string | null;
  timestamp: string;
}
