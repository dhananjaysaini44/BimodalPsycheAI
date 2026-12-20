"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { authService } from "@/services/auth.service";
import { profileService } from "@/services/profile.service";
import { setAccessToken } from "@/lib/api";
import type { UserProfile } from "@/types/api.types";

interface AuthContextValue {
  profile: UserProfile | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  reloadProfile: () => Promise<UserProfile>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [isAuthenticated, setAuthenticated] = useState(false);
  const [isLoading, setLoading] = useState(true);

  const reloadProfile = useCallback(async () => {
    const nextProfile = await profileService.getProfile();
    setProfile(nextProfile);
    return nextProfile;
  }, []);

  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const token = await authService.refresh();
        if (!active) return;
        if (!token) {
          setAuthenticated(false);
          return;
        }
        setAuthenticated(true);
        const currentProfile = await profileService.getProfile();
        if (active) setProfile(currentProfile);
      } catch {
        setAccessToken(null);
        if (active) {
          setAuthenticated(false);
          setProfile(null);
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    await authService.login(email, password);
    const currentProfile = await profileService.getProfile();
    setProfile(currentProfile);
    setAuthenticated(true);
  }, []);

  const logout = useCallback(async () => {
    try {
      await authService.logout();
    } finally {
      setAuthenticated(false);
      setProfile(null);
    }
  }, []);

  const value = useMemo(
    () => ({
      profile,
      isAuthenticated,
      isLoading,
      login,
      logout,
      reloadProfile,
    }),
    [profile, isAuthenticated, isLoading, login, logout, reloadProfile],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuthContext() {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuthContext must be used within AuthProvider");
  return context;
}

