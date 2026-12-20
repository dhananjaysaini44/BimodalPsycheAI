"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/layout/Navbar";
import { TermsContent } from "@/components/terms/TermsContent";
import { PrivacyContent } from "@/components/privacy/PrivacyContent";
import { authService } from "@/services/auth.service";
import { useAuth } from "@/hooks/useAuth";
import { errorHandler } from "@/utils/errorHandler";
import type { UserProfile } from "@/types/api.types";

const verificationStorageKey = "psycheai.registration.email-verification";
const registrationWindowMs = 15 * 60 * 1000;

type LegalDocument = "terms" | "privacy";

export default function SignupPage() {
  const router = useRouter();
  const { login } = useAuth();
  const [step, setStep] = useState<"email" | "otp" | "profile">("email");
  const [email, setEmail] = useState("");
  const [otp, setOtp] = useState("");
  const [password, setPassword] = useState("");
  const [firstName, setFirstName] = useState("");
  const [lastName, setLastName] = useState("");
  const [dateOfBirth, setDateOfBirth] = useState("");
  const [gender, setGender] = useState<UserProfile["gender"]>("FEMALE");
  const [maritalStatus, setMaritalStatus] = useState<UserProfile["maritalStatus"]>("SINGLE");
  const [employmentType, setEmploymentType] = useState<UserProfile["employmentType"]>("EMPLOYED");
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [privacyAccepted, setPrivacyAccepted] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [verifiedEmail, setVerifiedEmail] = useState<string | null>(null);
  const [verificationRestored, setVerificationRestored] = useState(false);
  const [legalDocument, setLegalDocument] = useState<LegalDocument | null>(null);

  useEffect(() => {
    try {
      const saved = sessionStorage.getItem(verificationStorageKey);
      if (saved) {
        const parsed: unknown = JSON.parse(saved);
        if (
          typeof parsed === "object" &&
          parsed !== null &&
          "email" in parsed &&
          "verifiedAt" in parsed &&
          typeof parsed.email === "string" &&
          typeof parsed.verifiedAt === "number" &&
          parsed.verifiedAt <= Date.now() &&
          Date.now() - parsed.verifiedAt < registrationWindowMs
        ) {
          const normalizedEmail = parsed.email.trim().toLowerCase();
          setEmail(normalizedEmail);
          setVerifiedEmail(normalizedEmail);
          setStep("profile");
          setMessage("This email is already verified. Continue creating your account.");
        } else {
          sessionStorage.removeItem(verificationStorageKey);
        }
      }
    } catch {
      setError("This browser could not restore email verification. Please verify your email again.");
    } finally {
      setVerificationRestored(true);
    }
  }, []);

  useEffect(() => {
    if (!legalDocument) return;
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setLegalDocument(null);
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [legalDocument]);

  const emailIsVerified = verifiedEmail === email.trim().toLowerCase();

  async function sendOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (emailIsVerified) {
      setStep("profile");
      setMessage("This email is already verified. Continue creating your account.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await authService.sendOtp(email);
      setStep("otp");
      setMessage("A six-digit verification code was sent to your email.");
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function verifyOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const normalizedEmail = email.trim().toLowerCase();
      await authService.verifyOtp(normalizedEmail, otp);
      setEmail(normalizedEmail);
      setVerifiedEmail(normalizedEmail);
      setStep("profile");
      setMessage("Email verified. Complete your profile to create your account.");
      try {
        sessionStorage.setItem(
          verificationStorageKey,
          JSON.stringify({ email: normalizedEmail, verifiedAt: Date.now() }),
        );
      } catch {
        setMessage("Email verified. Complete your account now; this browser could not save the verification for later.");
      }
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function register(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await authService.register({
        email,
        password,
        firstName,
        lastName,
        dateOfBirth,
        gender,
        maritalStatus,
        employmentType,
        termsAccepted: true,
        privacyPolicyAccepted: true,
      });
      sessionStorage.removeItem(verificationStorageKey);
      setVerifiedEmail(null);
      await login(email, password);
      router.replace("/dashboard");
    } catch (caught) {
      const errorMessage = errorHandler(caught);
      if (errorMessage.toLowerCase().includes("email not verified")) {
        sessionStorage.removeItem(verificationStorageKey);
        setVerifiedEmail(null);
        setStep("otp");
        setError("Email verification expired. Verify your email again to continue.");
      } else {
        setError(errorMessage);
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Navbar />
      <main className="flex min-h-screen items-center justify-center bg-[#2F2F2F] px-4 py-24">
        <section className="w-full max-w-2xl space-y-5 rounded-3xl bg-[#F2EDE7] p-8 text-[#2F2F2F] shadow-2xl">
          <div>
            <p className="font-serif text-3xl italic">PsycheAI</p>
            <h1 className="mt-4 text-2xl font-semibold">Create your account</h1>
            <p className="mt-1 text-sm text-neutral-600">
              Verify your email, complete your profile, and accept the current consent documents.
            </p>
          </div>
          {step === "email" && verificationRestored && (
            <form onSubmit={sendOtp} className="space-y-4">
              <label className="block text-sm font-medium">
                Email
                <input type="email" autoComplete="email" required value={email} onChange={(event) => setEmail(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5" />
              </label>
              {emailIsVerified ? (
                <div className="space-y-3">
                  <p role="status" className="rounded-xl bg-green-50 p-3 text-sm text-green-900">
                    This email is already verified. No new code is needed.
                  </p>
                  <button type="button" onClick={() => setStep("profile")} className="w-full rounded-full bg-[#4F735C] px-4 py-3 font-semibold text-white">
                    Continue account setup
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      sessionStorage.removeItem(verificationStorageKey);
                      setVerifiedEmail(null);
                      setEmail("");
                      setOtp("");
                      setMessage(null);
                    }}
                    className="w-full rounded-full border border-neutral-300 px-4 py-3 text-sm font-semibold"
                  >
                    Use a different email
                  </button>
                </div>
              ) : (
                <button disabled={busy || !verificationRestored} className="w-full rounded-full bg-[#4F735C] px-4 py-3 font-semibold text-white disabled:opacity-60">
                  {busy ? "Sending code..." : "Send verification code"}
                </button>
              )}
            </form>
          )}
          {step === "otp" && (
            <form onSubmit={verifyOtp} className="space-y-4">
              <label className="block text-sm font-medium">
                Six-digit email code
                <input inputMode="numeric" pattern="[0-9]{6}" maxLength={6} required value={otp} onChange={(event) => setOtp(event.target.value.replace(/\D/g, "").slice(0, 6))} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5 tracking-[0.3em]" />
              </label>
              <div className="flex gap-3">
                <button type="button" onClick={() => setStep("email")} className="w-1/3 rounded-full border border-neutral-300 px-4 py-3 font-semibold">Back</button>
                <button disabled={busy} className="flex-1 rounded-full bg-[#4F735C] px-4 py-3 font-semibold text-white disabled:opacity-60">{busy ? "Verifying..." : "Verify email"}</button>
              </div>
            </form>
          )}
          {step === "profile" && (
            <>
            <p className="rounded-xl bg-green-50 p-3 text-sm text-green-900">
              Email verified: <span className="font-semibold">{email}</span>
            </p>
            <form onSubmit={register} className="grid gap-4 sm:grid-cols-2">
              <label className="text-sm font-medium">First name<input required maxLength={100} value={firstName} onChange={(event) => setFirstName(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5" /></label>
              <label className="text-sm font-medium">Last name<input maxLength={100} value={lastName} onChange={(event) => setLastName(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5" /></label>
              <label className="text-sm font-medium">Date of birth<input type="date" required max={new Date().toISOString().slice(0, 10)} value={dateOfBirth} onChange={(event) => setDateOfBirth(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5" /></label>
              <label className="text-sm font-medium">Gender<select value={gender} onChange={(event) => setGender(event.target.value as UserProfile["gender"])} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5"><option value="MALE">Male</option><option value="FEMALE">Female</option><option value="OTHERS">Other</option></select></label>
              <label className="text-sm font-medium">Marital status<select value={maritalStatus} onChange={(event) => setMaritalStatus(event.target.value as UserProfile["maritalStatus"])} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5"><option value="SINGLE">Single</option><option value="MARRIED">Married</option><option value="DIVORCED">Divorced</option><option value="WIDOWED">Widowed</option></select></label>
              <label className="text-sm font-medium">Employment<select value={employmentType} onChange={(event) => setEmploymentType(event.target.value as UserProfile["employmentType"])} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5"><option value="STUDENT">Student</option><option value="SELF_EMPLOYED">Self-employed</option><option value="EMPLOYED">Employed</option><option value="UNEMPLOYED">Unemployed</option><option value="OTHERS">Other</option><option value="RETIRED">Retired</option></select></label>
              <label className="text-sm font-medium sm:col-span-2">Password<input type="password" autoComplete="new-password" minLength={8} maxLength={72} required value={password} onChange={(event) => setPassword(event.target.value)} className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5" /></label>
              <label className="flex items-start gap-2 text-sm sm:col-span-2"><input type="checkbox" required checked={termsAccepted} onChange={(event) => setTermsAccepted(event.target.checked)} /><span>I accept the <button type="button" onClick={() => setLegalDocument("terms")} className="font-semibold text-[#4F735C] underline">Terms of Service</button>.</span></label>
              <label className="flex items-start gap-2 text-sm sm:col-span-2"><input type="checkbox" required checked={privacyAccepted} onChange={(event) => setPrivacyAccepted(event.target.checked)} /><span>I accept the <button type="button" onClick={() => setLegalDocument("privacy")} className="font-semibold text-[#4F735C] underline">Privacy Policy</button>.</span></label>
              <button disabled={busy || !termsAccepted || !privacyAccepted} className="rounded-full bg-[#4F735C] px-4 py-3 font-semibold text-white disabled:opacity-60 sm:col-span-2">{busy ? "Creating account..." : "Create account"}</button>
            </form>
            <button type="button" onClick={() => setStep("email")} className="w-full text-sm font-semibold text-[#4F735C] underline">Back to email verification</button>
            </>
          )}
          {message && <p role="status" className="text-sm text-[#4F735C]">{message}</p>}
          {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
          <p className="text-center text-sm text-neutral-600">Already registered? <Link href="/login" className="font-semibold text-[#4F735C]">Sign in</Link></p>
        </section>
      </main>
      {legalDocument && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-black/70 p-3 sm:p-6">
          <section
            role="dialog"
            aria-modal="true"
            aria-label={legalDocument === "terms" ? "Terms of Service" : "Privacy Policy"}
            className="flex max-h-[92vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl bg-[#F2EDE7] text-[#2F2F2F] shadow-2xl"
          >
            <header className="flex items-center justify-between border-b border-neutral-300 px-5 py-3">
              <p className="text-sm font-semibold">Review before continuing</p>
              <button
                type="button"
                autoFocus
                aria-label="Close and return to account setup"
                onClick={() => setLegalDocument(null)}
                className="flex h-9 w-9 items-center justify-center rounded-full bg-[#2F2F2F] text-2xl leading-none text-[#F2EDE7] hover:bg-[#4F735C] focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4F735C]"
              >
                ×
              </button>
            </header>
            <div className="overflow-y-auto p-3 sm:p-5">
              {legalDocument === "terms" ? <TermsContent /> : <PrivacyContent />}
            </div>
          </section>
        </div>
      )}
    </>
  );
}
