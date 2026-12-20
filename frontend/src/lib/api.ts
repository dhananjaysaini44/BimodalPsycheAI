const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL ??
  process.env.NEXT_PUBLIC_API_URL ??
  "http://localhost:8080"
).replace(/\/+$/, "");

let accessToken: string | null = null;
let refreshInFlight: Promise<string | null> | null = null;

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export function setAccessToken(token: string | null) {
  accessToken = token;
}

async function refreshAccessToken(): Promise<string | null> {
  if (!refreshInFlight) {
    refreshInFlight = (async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/auth/refresh`, {
          method: "POST",
          credentials: "include",
        });
        if (!response.ok) {
          accessToken = null;
          return null;
        }
        const result = (await response.json()) as { token?: string };
        accessToken = result.token ?? null;
        return accessToken;
      } catch {
        accessToken = null;
        return null;
      }
    })().finally(() => {
      refreshInFlight = null;
    });
  }
  return refreshInFlight;
}

async function readError(response: Response): Promise<ApiError> {
  let message = response.statusText || "Request failed";
  const responseBody = await response.text().catch(() => "");
  if (!responseBody) return new ApiError(message, response.status);

  try {
    const body = JSON.parse(responseBody) as unknown;
    if (typeof body === "string") {
      message = body;
    } else if (body !== null && typeof body === "object") {
      const fields = body as Record<string, unknown>;
      const primaryMessage = [fields.message, fields.detail, fields.error].find(
        (value): value is string => typeof value === "string" && value.length > 0,
      );
      if (primaryMessage) {
        message = primaryMessage;
      } else if (fields.errors !== null && typeof fields.errors === "object") {
        const details = Object.values(fields.errors).filter(
          (value): value is string => typeof value === "string",
        );
        message = details.join(", ") || responseBody;
      } else {
        const details = Object.values(fields).filter(
          (value): value is string => typeof value === "string",
        );
        message = details.join(", ") || responseBody;
      }
    } else {
      message = responseBody;
    }
  } catch {
    message = responseBody;
  }
  return new ApiError(message, response.status);
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  retryUnauthorized = true,
): Promise<T> {
  const headers = new Headers(init.headers);
  const isFormData =
    typeof FormData !== "undefined" && init.body instanceof FormData;
  if (init.body !== undefined && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const isAuthRoute = path.startsWith("/auth/");
  if (accessToken && !isAuthRoute) {
    headers.set("Authorization", `Bearer ${accessToken}`);
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });

  if (response.status === 401 && retryUnauthorized && !isAuthRoute) {
    const refreshedToken = await refreshAccessToken();
    if (refreshedToken) {
      return request<T>(
        path,
        {
          ...init,
          headers: new Headers({
            ...Object.fromEntries(headers.entries()),
            Authorization: `Bearer ${refreshedToken}`,
          }),
        },
        false,
      );
    }
  }

  if (!response.ok) throw await readError(response);
  if (response.status === 204) return undefined as T;

  const text = await response.text();
  if (!text) return undefined as T;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) return JSON.parse(text) as T;
  return text as T;
}

function jsonBody(body: unknown): BodyInit {
  return JSON.stringify(body);
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body?: unknown) =>
    request<T>(path, {
      method: "POST",
      ...(body === undefined ? {} : { body: jsonBody(body) }),
    }),
  put: <T>(path: string, body: unknown) =>
    request<T>(path, { method: "PUT", body: jsonBody(body) }),
  delete: <T>(path: string, body?: unknown) =>
    request<T>(path, {
      method: "DELETE",
      ...(body === undefined ? {} : { body: jsonBody(body) }),
    }),
  upload: <T>(path: string, form: FormData) =>
    request<T>(path, { method: "POST", body: form }),
  refresh: refreshAccessToken,
};

