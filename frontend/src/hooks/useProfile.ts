import { useAuthContext } from "@/context/AuthContext";

export function useProfile() {
  const { profile, reloadProfile, isLoading } = useAuthContext();
  return { profile, reloadProfile, isLoading };
}

