import type { LoginResponse, RegisterRequest } from "@/types/api.types";
import { api, setAccessToken } from "@/lib/api";

export const authService = {
  sendOtp: (email: string) =>
    api.post<string>("/auth/send-otp", { email }),

  verifyOtp: (email: string, otp: string) =>
    api.post<string>("/auth/verify-otp", { email, otp }),

  register: (request: RegisterRequest) =>
    api.post<string>("/auth/register", request),

  async login(email: string, password: string) {
    const response = await api.post<LoginResponse>("/auth/login", {
      email,
      password,
    });
    setAccessToken(response.token);
    return response;
  },

  async refresh() {
    return api.refresh();
  },

  async logout() {
    try {
      await api.post<string>("/auth/logout");
    } finally {
      setAccessToken(null);
    }
  },
};

