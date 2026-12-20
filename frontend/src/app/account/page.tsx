"use client";

import { FormEvent, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { RequireAuth } from "@/components/auth/RequireAuth";
import { useAuth } from "@/hooks/useAuth";
import { useProfile } from "@/hooks/useProfile";
import { ApiError } from "@/lib/api";
import { profileService } from "@/services/profile.service";
import type { AccountSecurityAction, UserProfile } from "@/types/api.types";
import { errorHandler } from "@/utils/errorHandler";

const genders: UserProfile["gender"][] = ["MALE", "FEMALE", "OTHERS"];
const maritalStatuses: UserProfile["maritalStatus"][] = ["SINGLE", "MARRIED", "DIVORCED", "WIDOWED"];
const employmentTypes: UserProfile["employmentType"][] = [
  "STUDENT", "SELF_EMPLOYED", "EMPLOYED", "UNEMPLOYED", "OTHERS", "RETIRED",
];

type SecurityCodeFeedback = {
  action: "password" | "deletion";
  kind: "error" | "status";
  message: string;
};

function AccountPageContent() {
  const router = useRouter();
  const { profile, reloadProfile } = useProfile();
  const { logout } = useAuth();
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  const [dateOfBirth, setDateOfBirth] = useState("");
  const [gender, setGender] = useState<UserProfile["gender"]>("OTHERS");
  const [maritalStatus, setMaritalStatus] = useState<UserProfile["maritalStatus"]>("SINGLE");
  const [employmentType, setEmploymentType] = useState<UserProfile["employmentType"]>("EMPLOYED");
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [passwordOtp, setPasswordOtp] = useState("");
  const [deletePassword, setDeletePassword] = useState("");
  const [deleteOtp, setDeleteOtp] = useState("");
  const [deleteConfirmed, setDeleteConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [otpCooldownSeconds, setOtpCooldownSeconds] = useState(0);
  const [profileError, setProfileError] = useState<string | null>(null);
  const [securityCodeFeedback, setSecurityCodeFeedback] = useState<SecurityCodeFeedback | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!profile) return;
    setFirstName(profile.firstName);
    setLastName(profile.lastName ?? "");
    setDateOfBirth(profile.dateOfBirth);
    setGender(profile.gender);
    setMaritalStatus(profile.maritalStatus);
    setEmploymentType(profile.employmentType);
  }, [profile]);

  useEffect(() => {
    if (otpCooldownSeconds <= 0) return;
    const timer = window.setTimeout(
      () => setOtpCooldownSeconds((seconds) => Math.max(0, seconds - 1)),
      1000,
    );
    return () => window.clearTimeout(timer);
  }, [otpCooldownSeconds]);

  async function saveProfile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setProfileError(null);
    setNotice(null);
    try {
      await profileService.updateProfile({
        firstName,
        lastName,
        dateOfBirth,
        gender,
        maritalStatus,
        employmentType,
      });
      await reloadProfile();
      setNotice("Profile updated.");
    } catch (caught) {
      setProfileError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function sendSecurityCode(action: "password" | "deletion") {
    setBusy(true);
    setSecurityCodeFeedback(null);
    setNotice(null);
    try {
      const requestAction: AccountSecurityAction =
        action === "deletion" ? "ACCOUNT_DELETION" : "PASSWORD_CHANGE";
      await profileService.sendSecurityOtp(requestAction);
      setOtpCooldownSeconds(60);
      setPasswordOtp("");
      setDeleteOtp("");
      setSecurityCodeFeedback({
        action,
        kind: "status",
        message: `A one-time security code was sent to ${profile?.email}. Use it to confirm ${
          action === "deletion" ? "account deletion" : "your password change"
        }. It expires in five minutes and can confirm only one action.`,
      });
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 429) {
        setOtpCooldownSeconds(60);
        setSecurityCodeFeedback({
          action,
          kind: "status",
          message: "A code was requested recently. Reuse the latest code from your email, or wait for the resend timer.",
        });
      } else {
        setSecurityCodeFeedback({ action, kind: "error", message: errorHandler(caught) });
      }
    } finally {
      setBusy(false);
    }
  }

  async function changePassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setPasswordError(null);
    setNotice(null);
    try {
      await profileService.changePassword({ currentPassword, newPassword, otp: passwordOtp });
      setCurrentPassword("");
      setNewPassword("");
      setPasswordOtp("");
      let logoutNotice = "";
      try {
        await logout();
      } catch (caught) {
        logoutNotice = ` Sign in again; local logout reported: ${errorHandler(caught)}`;
      }
      setNotice(`Password changed. Please sign in with your new password.${logoutNotice}`);
      router.replace("/login");
    } catch (caught) {
      setPasswordError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function deleteAccount(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!deleteConfirmed) {
      setDeleteError("Confirm that you understand account deletion is permanent.");
      return;
    }
    setBusy(true);
    setDeleteError(null);
    try {
      await profileService.deleteAccount({ currentPassword: deletePassword, otp: deleteOtp });
      setDeletePassword("");
      setDeleteOtp("");
      try {
        await logout();
      } catch (caught) {
        setNotice(`Account deleted. Local logout reported: ${errorHandler(caught)}`);
      }
      router.replace("/");
    } catch (caught) {
      setDeleteError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#2F2F2F] p-3 text-[#2F2F2F] sm:p-6">
      <div className="mx-auto max-w-5xl rounded-[2rem] bg-[#F2EDE7] p-5 shadow-2xl sm:p-8">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <button
              type="button"
              onClick={() => router.replace("/dashboard")}
              className="text-sm font-semibold text-[#4F735C]"
            >
              ← Back to dashboard
            </button>
            <h1 className="mt-3 text-2xl font-semibold">Account settings</h1>
            <p className="text-sm text-neutral-600">View and manage your account information and security.</p>
          </div>
          <span className="rounded-full bg-white px-4 py-2 text-sm">{profile?.email}</span>
        </header>

        {notice && <p role="status" className="mt-5 rounded-xl bg-green-50 p-3 text-sm text-green-900">{notice}</p>}

        <section className="mt-6 rounded-2xl bg-white p-5">
          <h2 className="text-lg font-semibold">Profile information</h2>
          <form onSubmit={saveProfile} className="mt-4 grid gap-4 sm:grid-cols-2">
            <label className="text-sm font-medium">First name
              <input required maxLength={100} value={firstName} onChange={(event) => setFirstName(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium">Last name
              <input maxLength={100} value={lastName} onChange={(event) => setLastName(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium">Date of birth
              <input type="date" required max={new Date().toISOString().slice(0, 10)} value={dateOfBirth} onChange={(event) => setDateOfBirth(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium">Gender
              <select value={gender} onChange={(event) => setGender(event.target.value as UserProfile["gender"])} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5">
                {genders.map((value) => <option key={value} value={value}>{value.replaceAll("_", " ")}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Marital status
              <select value={maritalStatus} onChange={(event) => setMaritalStatus(event.target.value as UserProfile["maritalStatus"])} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5">
                {maritalStatuses.map((value) => <option key={value} value={value}>{value.replaceAll("_", " ")}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Employment
              <select value={employmentType} onChange={(event) => setEmploymentType(event.target.value as UserProfile["employmentType"])} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5">
                {employmentTypes.map((value) => <option key={value} value={value}>{value.replaceAll("_", " ")}</option>)}
              </select>
            </label>
            <button disabled={busy || !profile} className="rounded-full bg-[#4F735C] px-5 py-3 font-semibold text-white disabled:opacity-50 sm:col-span-2">Save profile</button>
            {profileError && <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-800 sm:col-span-2">{profileError}</p>}
          </form>
        </section>

        <section className="mt-5 rounded-2xl bg-white p-5">
          <h2 className="text-lg font-semibold">Password and account security</h2>
          <p className="mt-1 text-sm text-neutral-600">Request a six-digit code by email before changing your password or deleting your account. Each code is single-use: it confirms only one action. Request a new code for another action after the resend cooldown.</p>
          <button type="button" disabled={busy || otpCooldownSeconds > 0} onClick={() => void sendSecurityCode("password")} className="mt-4 rounded-full border border-[#4F735C] px-5 py-2.5 text-sm font-semibold text-[#4F735C] disabled:opacity-50">
            {otpCooldownSeconds > 0 ? `Resend in ${otpCooldownSeconds}s` : "Send code for password change"}
          </button>
          {securityCodeFeedback?.action === "password" && (
            <p role={securityCodeFeedback.kind === "error" ? "alert" : "status"} className={`mt-3 rounded-xl p-3 text-sm ${securityCodeFeedback.kind === "error" ? "bg-red-50 text-red-800" : "bg-green-50 text-green-900"}`}>
              {securityCodeFeedback.message}
            </p>
          )}
          <form onSubmit={changePassword} className="mt-5 grid gap-4 sm:grid-cols-2">
            <label className="text-sm font-medium">Current password
              <input type="password" autoComplete="current-password" required value={currentPassword} onChange={(event) => setCurrentPassword(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium">New password
              <input type="password" autoComplete="new-password" minLength={8} maxLength={72} required value={newPassword} onChange={(event) => setNewPassword(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium sm:col-span-2">Email security code
              <input inputMode="numeric" pattern="[0-9]{6}" maxLength={6} required value={passwordOtp} onChange={(event) => setPasswordOtp(event.target.value.replace(/\D/g, "").slice(0, 6))} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <button disabled={busy} className="rounded-full bg-[#4F735C] px-5 py-3 font-semibold text-white disabled:opacity-50 sm:col-span-2">Change password</button>
            {passwordError && <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-800 sm:col-span-2">{passwordError}</p>}
          </form>
        </section>

        <section className="mt-5 rounded-2xl border border-red-200 bg-white p-5">
          <h2 className="text-lg font-semibold text-red-800">Delete account permanently</h2>
          <p className="mt-1 text-sm text-neutral-600">This permanently removes your account and associated data. A one-time email security code is required; after it is used for deletion, it cannot be reused for a password change.</p>
          <button type="button" disabled={busy || otpCooldownSeconds > 0} onClick={() => void sendSecurityCode("deletion")} className="mt-4 rounded-full border border-red-300 px-5 py-2.5 text-sm font-semibold text-red-800 disabled:opacity-50">
            {otpCooldownSeconds > 0 ? `Resend in ${otpCooldownSeconds}s` : "Send code for account deletion"}
          </button>
          {securityCodeFeedback?.action === "deletion" && (
            <p role={securityCodeFeedback.kind === "error" ? "alert" : "status"} className={`mt-3 rounded-xl p-3 text-sm ${securityCodeFeedback.kind === "error" ? "bg-red-50 text-red-800" : "bg-green-50 text-green-900"}`}>
              {securityCodeFeedback.message}
            </p>
          )}
          <form onSubmit={deleteAccount} className="mt-4 grid gap-4 sm:grid-cols-2">
            <label className="text-sm font-medium">Confirm current password
              <input type="password" autoComplete="current-password" required value={deletePassword} onChange={(event) => setDeletePassword(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="text-sm font-medium">Email security code
              <input inputMode="numeric" pattern="[0-9]{6}" maxLength={6} required value={deleteOtp} onChange={(event) => setDeleteOtp(event.target.value.replace(/\D/g, "").slice(0, 6))} className="mt-1 w-full rounded-xl border border-neutral-300 px-3 py-2.5" />
            </label>
            <label className="flex items-start gap-2 text-sm sm:col-span-2">
              <input type="checkbox" checked={deleteConfirmed} onChange={(event) => setDeleteConfirmed(event.target.checked)} />
              <span>I understand this action is permanent and cannot be undone.</span>
            </label>
            <button disabled={busy || !deleteConfirmed} className="rounded-full bg-red-700 px-5 py-3 font-semibold text-white disabled:opacity-50 sm:col-span-2">Permanently delete my account</button>
            {deleteError && <p role="alert" className="rounded-xl bg-red-50 p-3 text-sm text-red-800 sm:col-span-2">{deleteError}</p>}
          </form>
        </section>
      </div>
    </main>
  );
}

export default function AccountPage() {
  return <RequireAuth><AccountPageContent /></RequireAuth>;
}
