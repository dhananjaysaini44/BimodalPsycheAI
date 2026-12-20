"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import Navbar from "@/components/layout/Navbar";
import { useAuth } from "@/hooks/useAuth";
import { errorHandler } from "@/utils/errorHandler";

export default function LoginPage() {
  const router = useRouter();
  const { login, isAuthenticated, isLoading } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!isLoading && isAuthenticated) router.replace("/dashboard");
  }, [isAuthenticated, isLoading, router]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(email, password);
      router.replace("/dashboard");
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <Navbar />
      <main className="flex min-h-screen items-center justify-center bg-[#2F2F2F] px-4 py-24">
        <form
          onSubmit={submit}
          className="w-full max-w-md space-y-5 rounded-3xl bg-[#F2EDE7] p-8 text-[#2F2F2F] shadow-2xl"
        >
          <div>
            <p className="font-serif text-3xl italic">PsycheAI</p>
            <h1 className="mt-4 text-2xl font-semibold">Welcome back</h1>
            <p className="mt-1 text-sm text-neutral-600">
              Sign in to view your screening sessions.
            </p>
          </div>
          <label className="block text-sm font-medium">
            Email
            <input
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5"
            />
          </label>
          <label className="block text-sm font-medium">
            Password
            <input
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              className="mt-1 w-full rounded-xl border border-neutral-300 bg-white px-3 py-2.5"
            />
          </label>
          {error && <p role="alert" className="text-sm text-red-700">{error}</p>}
          <button
            disabled={busy}
            className="w-full rounded-full bg-[#4F735C] px-4 py-3 font-semibold text-white disabled:opacity-60"
          >
            {busy ? "Signing in..." : "Sign in"}
          </button>
          <p className="text-center text-sm text-neutral-600">
            No account yet? <Link href="/signup" className="font-semibold text-[#4F735C]">Create one</Link>
          </p>
        </form>
      </main>
    </>
  );
}
