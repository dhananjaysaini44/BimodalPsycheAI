"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { RequireAuth } from "@/components/auth/RequireAuth";
import { assessmentService } from "@/services/assessment.service";
import { errorHandler } from "@/utils/errorHandler";
import type { SessionPathway } from "@/types/api.types";

function NewSessionContent() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function start(pathway: SessionPathway) {
    setBusy(true);
    setError(null);
    try {
      const existing = await assessmentService.getDraft();
      if (existing) {
        router.replace(`/assessment/${existing.id}`);
        return;
      }
      const session = await assessmentService.startSession(pathway);
      router.replace(`/assessment/${session.id}`);
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="min-h-screen bg-[#2F2F2F] px-4 py-12 text-[#2F2F2F]">
      <div className="mx-auto max-w-3xl rounded-[2rem] bg-[#F2EDE7] p-6 shadow-2xl sm:p-10">
        <a href="/dashboard" className="text-sm font-semibold text-[#4F735C]">← Dashboard</a>
        <p className="mt-6 font-serif text-2xl italic">PsycheAI</p>
        <h1 className="mt-2 text-3xl font-semibold">Choose a screening pathway</h1>
        <p className="mt-2 text-neutral-600">Your pathway is fixed once a session starts. You can have only one unfinished session at a time.</p>
        {error && <p role="alert" className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800">{error}</p>}
        <div className="mt-7 grid gap-4 sm:grid-cols-2">
          <button disabled={busy} onClick={() => void start("VOICE")} className="rounded-2xl bg-white p-6 text-left shadow-sm transition hover:-translate-y-1 disabled:opacity-60">
            <span className="text-sm font-semibold text-[#4F735C]">VOICE</span>
            <h2 className="mt-2 text-xl font-semibold">Voice interview</h2>
            <p className="mt-2 text-sm text-neutral-600">Respond aloud to the guided prompts in one continuous recording. Requires microphone permission.</p>
          </button>
          <button disabled={busy} onClick={() => void start("PHQ8")} className="rounded-2xl bg-white p-6 text-left shadow-sm transition hover:-translate-y-1 disabled:opacity-60">
            <span className="text-sm font-semibold text-[#4F735C]">PHQ-8</span>
            <h2 className="mt-2 text-xl font-semibold">Questionnaire</h2>
            <p className="mt-2 text-sm text-neutral-600">Answer eight questions about the past two weeks. Scoring is deterministic and text answers are not used for crisis detection.</p>
          </button>
        </div>
        {busy && <p role="status" className="mt-4 text-sm text-neutral-600">Starting session…</p>}
      </div>
    </main>
  );
}

export default function NewSessionPage() {
  return <RequireAuth><NewSessionContent /></RequireAuth>;
}
