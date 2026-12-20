import { api } from "@/lib/api";
import type { AccountSecurityAction, UserProfile } from "@/types/api.types";

export interface UpdateProfileRequest {
  firstName: string;
  lastName: string;
  dateOfBirth: string;
  gender: UserProfile["gender"];
  maritalStatus: UserProfile["maritalStatus"];
  employmentType: UserProfile["employmentType"];
}

export const profileService = {
  getProfile: () => api.get<UserProfile>("/user/profile"),
  updateProfile: (profile: UpdateProfileRequest) =>
    api.put<UserProfile>("/user/profile", profile),
  sendSecurityOtp: (action: AccountSecurityAction) =>
    api.post<string>("/user/security/send-otp", { action }),
  changePassword: (request: {
    currentPassword: string;
    newPassword: string;
    otp: string;
  }) => api.put<void>("/user/password", request),
  deleteAccount: (request: { currentPassword: string; otp: string }) =>
    api.delete<void>("/user/account", request),
};

