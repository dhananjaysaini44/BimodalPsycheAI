"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { RequireAuth } from "@/components/auth/RequireAuth";
import { ErrorToast } from "@/components/ui/ErrorToast";
import { useAuth } from "@/hooks/useAuth";
import { assessmentService } from "@/services/assessment.service";
import { errorHandler } from "@/utils/errorHandler";
import type { CrisisResource, SessionResponse } from "@/types/api.types";

function DashboardContent() {
  const router = useRouter();
  const { profile, logout } = useAuth();
  const [sessions, setSessions] = useState<SessionResponse[]>([]);
  const [draft, setDraft] = useState<SessionResponse | null>(null);
  const [resources, setResources] = useState<CrisisResource[]>([]);
  const [busy, setBusy] = useState<number | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setError(null);
    setRefreshing(true);
    try {
      const [sessionRows, unfinished, support] = await Promise.all([
        assessmentService.listSessions(),
        assessmentService.getDraft(),
        assessmentService.getCrisisResources(),
      ]);
      setSessions(sessionRows);
      setDraft(unfinished ?? null);
      setResources(support);
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function openSession(session: SessionResponse) {
    setBusy(session.id);
    setError(null);
    try {
      await assessmentService.resumeSession(session.id);
      router.push(`/assessment/${session.id}`);
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(null);
    }
  }

  async function abandonSession(session: SessionResponse) {
    if (!window.confirm("Abandon this unfinished session? You can no longer resume it.")) return;
    setBusy(session.id);
    try {
      await assessmentService.abandonSession(session.id);
      await load();
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(null);
    }
  }

  async function deleteSession(session: SessionResponse) {
    if (!window.confirm("Permanently delete this session and its data?")) return;
    setBusy(session.id);
    try {
      await assessmentService.deleteSession(session.id);
      await load();
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(null);
    }
  }

  async function signOut() {
    try {
      await logout();
    } finally {
      router.replace("/login");
    }
  }

  const completedCount = sessions.filter((session) => session.status === "COMPLETED").length;
  const unfinishedStatuses = new Set(["DRAFT", "IN_PROGRESS", "PAUSED"]);

  return (
    <div className="min-h-screen bg-[#2F2F2F] p-3 text-[#2F2F2F] sm:p-5">
      <main className="mx-auto min-h-[calc(100vh-2.5rem)] max-w-6xl rounded-[2rem] bg-[#F2EDE7] p-5 shadow-2xl sm:p-8">
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="font-serif text-2xl italic">PsycheAI</p>
            <h1 className="mt-2 text-3xl font-semibold">Welcome, {profile?.firstName ?? "Participant"}</h1>
            <p className="text-sm text-neutral-600">Your private screening workspace</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Link href="/assessment/new-session" className="rounded-full bg-[#4F735C] px-5 py-3 text-sm font-semibold text-white">New screening</Link>
            <Link href="/account" className="rounded-full border border-neutral-300 px-4 py-3 text-sm font-semibold">Account</Link>
            <button onClick={signOut} className="rounded-full border border-neutral-300 px-4 py-3 text-sm font-semibold">Sign out</button>
          </div>
        </header>

        <ErrorToast message={error} />

        <section className="mt-7 grid gap-4 sm:grid-cols-3">
          <div className="rounded-2xl bg-white p-5"><p className="text-sm text-neutral-600">Completed screenings</p><p className="mt-2 text-3xl font-bold">{completedCount}</p></div>
          <div className="rounded-2xl bg-white p-5"><p className="text-sm text-neutral-600">Total sessions</p><p className="mt-2 text-3xl font-bold">{sessions.length}</p></div>
          <div className="rounded-2xl bg-[#2F2F2F] p-5 text-white"><p className="text-sm text-white/70">Privacy</p><p className="mt-2 font-semibold">Encrypted voice recordings</p></div>
        </section>

        {draft && (
          <section className="mt-7 rounded-2xl border border-[#4F735C]/30 bg-[#4F735C]/10 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="font-semibold">Unfinished {draft.pathway === "PHQ8" ? "PHQ-8" : "voice"} screening</h2>
                <p className="text-sm text-neutral-600">Session {draft.id} · {draft.status.replaceAll("_", " ")}</p>
              </div>
              <div className="flex gap-2">
                <button disabled={busy === draft.id} onClick={() => void openSession(draft)} className="rounded-full bg-[#4F735C] px-4 py-2 text-sm font-semibold text-white">Resume</button>
                <button disabled={busy === draft.id} onClick={() => void abandonSession(draft)} className="rounded-full border border-neutral-300 px-4 py-2 text-sm">Abandon</button>
              </div>
            </div>
          </section>
        )}

        <section className="mt-8">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div><h2 className="text-xl font-semibold">Session history</h2><p className="text-sm text-neutral-600">Review completed results or manage unfinished sessions.</p></div>
            <button
              disabled={refreshing}
              onClick={() => void load()}
              className="text-sm font-semibold text-[#4F735C] disabled:opacity-50"
            >
              {refreshing ? "Refreshing…" : "Refresh"}
            </button>
          </div>
          <div className="mt-4 space-y-3">
            {sessions.length === 0 && <p className="rounded-2xl bg-white p-5 text-sm text-neutral-600">No sessions yet. Start a screening when you are ready.</p>}
            {sessions.map((session) => (
              <article key={session.id} className="flex flex-wrap items-center justify-between gap-3 rounded-2xl bg-white p-4">
                <div>
                  <p className="font-semibold">Session {session.id} · {session.pathway === "PHQ8" ? "PHQ-8" : "Voice"}</p>
                  <p className="text-sm text-neutral-600">{new Date(session.createdAt).toLocaleString()} · {session.status.replaceAll("_", " ")}</p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {session.status === "COMPLETED" && <Link href={`/assessment/${session.id}`} className="rounded-full bg-[#4F735C] px-4 py-2 text-sm font-semibold text-white">View result</Link>}
                  {unfinishedStatuses.has(session.status) && <button disabled={busy === session.id} onClick={() => void openSession(session)} className="rounded-full bg-[#4F735C] px-4 py-2 text-sm font-semibold text-white">Resume</button>}
                  {unfinishedStatuses.has(session.status) && <button disabled={busy === session.id} onClick={() => void abandonSession(session)} className="rounded-full border border-neutral-300 px-4 py-2 text-sm">Abandon</button>}
                  <button disabled={busy === session.id} onClick={() => void deleteSession(session)} className="rounded-full border border-red-200 px-4 py-2 text-sm text-red-700">Delete</button>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="mt-8 rounded-2xl bg-white p-5">
          <h2 className="font-semibold">Crisis support resources</h2>
          <p className="mt-1 text-sm text-neutral-600">If you may be in immediate danger, contact your local emergency service.</p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {resources.map((resource, index) => (
              <div key={`${resource.name}-${index}`} className="rounded-xl bg-[#F2EDE7] p-4">
                <p className="font-semibold">{resource.name}</p>
                {resource.description && <p className="mt-1 text-sm text-neutral-600">{resource.description}</p>}
                <div className="mt-2 flex gap-3 text-sm text-[#4F735C]">
                  {resource.phone && <a href={`tel:${resource.phone}`}>{resource.phone}</a>}
                  {resource.url && <a href={resource.url} target="_blank" rel="noreferrer">Visit resource</a>}
                </div>
              </div>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}

export default function DashboardPage() {
  return <RequireAuth><DashboardContent /></RequireAuth>;
}
