"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import { RequireAuth } from "@/components/auth/RequireAuth";
import { ErrorToast } from "@/components/ui/ErrorToast";
import { useAudioRecorder } from "@/hooks/useAudioRecorder";
import { assessmentService } from "@/services/assessment.service";
import { resultsService } from "@/services/results.service";
import { ApiError } from "@/lib/api";
import { errorHandler } from "@/utils/errorHandler";
import type {
  AssessmentResult,
  CrisisResource,
  NextQuestion,
  QuestionBank,
  SafetyCheck,
  SessionAudio,
  SessionResponse,
  TurnHistory,
} from "@/types/api.types";

const phq8Questions = [
  "Little interest or pleasure in doing things",
  "Feeling down, depressed, or hopeless",
  "Trouble falling or staying asleep, or sleeping too much",
  "Feeling tired or having little energy",
  "Poor appetite or overeating",
  "Feeling bad about yourself — or that you are a failure or have let yourself or your family down",
  "Trouble concentrating on things, such as reading or watching television",
  "Moving or speaking so slowly that other people could have noticed, or the opposite — being so fidgety or restless that you have been moving around a lot more than usual",
];
const phq8Options = [
  "Not at all",
  "Several days",
  "More than half the days",
  "Nearly every day",
];

function ResourceList({ resources }: { resources: CrisisResource[] }) {
  if (!resources.length) {
    return <p className="text-sm text-neutral-600">If you are in immediate danger, contact your local emergency service.</p>;
  }
  return (
    <ul className="mt-3 space-y-3">
      {resources.map((resource, index) => (
        <li key={`${resource.name}-${index}`} className="rounded-xl bg-white/80 p-4">
          <p className="font-semibold">{resource.name}</p>
          {resource.description && <p className="mt-1 text-sm text-neutral-600">{resource.description}</p>}
          <div className="mt-2 flex flex-wrap gap-3 text-sm text-[#4F735C]">
            {resource.phone && <a href={`tel:${resource.phone}`}>{resource.phone}</a>}
            {resource.url && <a href={resource.url} target="_blank" rel="noreferrer">Open support resource</a>}
          </div>
        </li>
      ))}
    </ul>
  );
}

function AssessmentResultPanel({ result }: { result: AssessmentResult }) {
  const severityLabels: Record<string, string> = {
    LOW: "Lower screening range",
    MODERATE: "Moderate screening range",
    HIGH: "Higher screening range",
    MINIMAL: "Minimal symptoms reported",
    MILD: "Mild symptoms reported",
    MODERATELY_SEVERE: "More substantial symptoms reported",
    SEVERE: "Severe symptoms reported",
  };
  const severityLabel =
    severityLabels[result.severity] ?? result.severity.replaceAll("_", " ");

  return (
    <section className="mt-6 rounded-2xl bg-[#2F2F2F] p-6 text-white">
      <p className="text-xs uppercase tracking-widest text-[#A7C0AC]">Screening summary</p>
      <h2 className="mt-2 text-2xl font-semibold">{severityLabel}</h2>
      <div className="mt-5 grid gap-4 sm:grid-cols-2">
        <div className="rounded-xl bg-white/10 p-4">
          <h3 className="text-sm font-semibold">
            {result.pathway === "PHQ8" ? "PHQ-8 total" : "Estimated screening score"}
          </h3>
          <p className="mt-2 text-2xl font-semibold">{result.score.toFixed(1)} / 24</p>
          <p className="mt-2 text-sm text-white/75">
            {result.pathway === "PHQ8"
              ? "The total of your eight answers about the past two weeks. Higher totals mean more symptoms were reported."
              : "An estimate on a 0–24 scale based on your interview. Higher scores indicate stronger screening signals; this is not a questionnaire total."}
          </p>
        </div>
        {result.probability !== null && (
          <div className="rounded-xl bg-white/10 p-4">
            <h3 className="text-sm font-semibold">Model-estimated likelihood</h3>
            <p className="mt-2 text-2xl font-semibold">{(result.probability * 100).toFixed(1)}%</p>
            <p className="mt-2 text-sm text-white/75">
              This is the model’s estimate that the recording matches elevated screening indicators. It is not the chance that you personally have a condition.
            </p>
          </div>
        )}
      </div>
      <p className="mt-4 text-xs text-white/60">
        This automated screening is not a diagnosis or a substitute for evaluation by a qualified health professional.
      </p>
    </section>
  );
}

function CrisisBox({ resources, guidance }: { resources: CrisisResource[]; guidance?: string | null }) {
  return (
    <section className="mt-5 rounded-2xl border border-red-300 bg-red-50 p-5 text-red-950">
      <h2 className="font-semibold">Support is available</h2>
      <p className="mt-2 text-sm">{guidance || "Please consider contacting a trusted person or one of these support services."}</p>
      <ResourceList resources={resources} />
    </section>
  );
}

function AssessmentWorkspaceContent({ sessionId }: { sessionId: number }) {
  const router = useRouter();
  const recorder = useAudioRecorder();
  const [session, setSession] = useState<SessionResponse | null>(null);
  const [bank, setBank] = useState<QuestionBank | null>(null);
  const [nextQuestion, setNextQuestion] = useState<NextQuestion | null>(null);
  const [turns, setTurns] = useState<TurnHistory[]>([]);
  const [audioFile, setAudioFile] = useState<SessionAudio | null>(null);
  const [phqAnswers, setPhqAnswers] = useState<(number | null)[]>(Array(8).fill(null));
  const [resources, setResources] = useState<CrisisResource[]>([]);
  const [result, setResult] = useState<AssessmentResult | null>(null);
  const [safetyCheck, setSafetyCheck] = useState<SafetyCheck | null>(null);
  const [safetyText, setSafetyText] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [reloadCounter, setReloadCounter] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [restartSessionId, setRestartSessionId] = useState<number | null>(null);

  const loadAssessment = useCallback(async () => {
    try {
      return await resultsService.getAssessment(sessionId);
    } catch (caught) {
      if (caught instanceof ApiError && caught.status === 404) {
        return resultsService.generateAssessment(sessionId);
      }
      throw caught;
    }
  }, [sessionId]);

  useEffect(() => {
    let active = true;
    let redirectingToDashboard = false;
    void (async () => {
      setLoading(true);
      setError(null);
      try {
        let currentSession: SessionResponse;
        try {
          currentSession = await assessmentService.getSession(sessionId);
        } catch (caught) {
          if (caught instanceof ApiError && caught.status === 404) {
            redirectingToDashboard = true;
            router.replace("/dashboard");
            return;
          }
          throw caught;
        }
        const support = await assessmentService.getCrisisResources();
        if (!active) return;
        setSession(currentSession);
        setResources(support);
        if (currentSession.status === "COMPLETED") {
          setResult(await loadAssessment());
          return;
        }
        if (currentSession.status !== "IN_PROGRESS") return;
        if (currentSession.pathway === "VOICE") {
          const [activeBank, next, history, audioMetadata] = await Promise.all([
            assessmentService.getActiveQuestionBank(),
            assessmentService.getNextQuestion(sessionId),
            assessmentService.getTurns(sessionId),
            assessmentService.getAudio(sessionId),
          ]);
          if (!active) return;
          setBank(activeBank);
          setNextQuestion(next);
          setTurns(history);
          setAudioFile(audioMetadata);
        } else {
          const answers = await assessmentService.getPhq8Answers(sessionId);
          if (!active) return;
          setPhqAnswers(answers.items.map((item) => item.answerScore));
        }
      } catch (caught) {
        if (active) setError(errorHandler(caught));
      } finally {
        if (active && !redirectingToDashboard) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [loadAssessment, reloadCounter, router, sessionId]);

  const answeredCount = turns.length;
  const promptsComplete = Boolean(nextQuestion && !nextQuestion.available);
  const totalThemes = useMemo(
    () => new Set(bank?.variants.map((variant) => variant.themeCode) ?? []).size,
    [bank],
  );
  const phqTotal = useMemo(
    () => phqAnswers.reduce<number>((total, answer) => total + (answer ?? 0), 0),
    [phqAnswers],
  );

  async function resume() {
    setBusy(true);
    setError(null);
    setSafetyCheck(null);
    try {
      await assessmentService.resumeSession(sessionId);
      setReloadCounter((count) => count + 1);
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function answerCurrentQuestion() {
    if (!nextQuestion?.question) return;
    if (!recorder.isRecording && !audioFile) {
      setError("Start the continuous voice recording before answering the prompts.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await assessmentService.answerQuestion(sessionId, nextQuestion.question.id);
      const [next, history] = await Promise.all([
        assessmentService.getNextQuestion(sessionId),
        assessmentService.getTurns(sessionId),
      ]);
      setNextQuestion(next);
      setTurns(history);
      setNotice(next.available
        ? "Prompt saved. Continue with the next prompt."
        : "All prompts are complete. Upload and submit your recording to see the result.");
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function submitVoiceInterview() {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (!audioFile) {
        const wav = recorder.isRecording ? await recorder.stop() : recorder.recording;
        if (!wav) throw new Error("Start recording and speak before submitting the interview.");
        setAudioFile(await assessmentService.uploadAudio(sessionId, wav));
      }

      const completion = await assessmentService.completeSession(sessionId);
      setSession(completion);
      if (completion.crisisDetected) {
        setSafetyCheck({
          crisisDetected: true,
          sessionStatus: completion.status,
          guidance: completion.crisisGuidance,
          resources: completion.crisisResources,
        });
        setResources(completion.crisisResources);
        setNotice("The session is paused. Review the support options before resuming.");
      } else {
        setResult(await loadAssessment());
      }
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function restartVoiceInterview() {
    if (!window.confirm(
      "Start this interview over from the first prompt? This will discard the current answers and recording.",
    )) return;

    setBusy(true);
    setError(null);
    setNotice(null);
    setRestartSessionId(null);
    try {
      const abandoned = await assessmentService.abandonSession(sessionId);
      setSession(abandoned);
      const restarted = await assessmentService.startSession("VOICE");
      setRestartSessionId(restarted.id);
      await assessmentService.deleteSession(sessionId);
      recorder.reset();
      router.replace(`/assessment/${restarted.id}`);
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function retryResult() {
    setBusy(true);
    setError(null);
    try {
      setResult(await loadAssessment());
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function submitPhq8(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!phqAnswers.every((answer): answer is number => answer !== null)) {
      setError("Answer all eight items before submitting.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await assessmentService.savePhq8Answers(sessionId, phqAnswers);
      const completed = await assessmentService.completeSession(sessionId);
      setSession(completed);
      setResult(await resultsService.generateAssessment(sessionId));
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  async function submitSafetyText(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setSafetyCheck(null);
    try {
      const response = await assessmentService.submitSafetyText(sessionId, safetyText);
      setSafetyCheck(response);
      setResources(response.resources);
      setSession((current) => current ? { ...current, status: response.sessionStatus } : current);
      setSafetyText("");
    } catch (caught) {
      setError(errorHandler(caught));
    } finally {
      setBusy(false);
    }
  }

  if (loading) {
    return <main className="min-h-screen bg-[#2F2F2F] p-6 text-white">Loading screening session…</main>;
  }
  if (!session) {
    return <main className="min-h-screen bg-[#2F2F2F] p-6 text-white"><p role="alert">{error ?? "Session not found."}</p><Link href="/dashboard">Return to dashboard</Link></main>;
  }

  const canWork = session.status === "IN_PROGRESS";
  const isComplete = session.status === "COMPLETED";
  const isPaused = session.status === "PAUSED";
  const hasVoiceRecording = recorder.isRecording || Boolean(recorder.recording) || Boolean(audioFile);

  return (
    <main className="min-h-screen bg-[#2F2F2F] p-3 text-[#2F2F2F] sm:p-6">
      <article className="mx-auto max-w-4xl rounded-[2rem] bg-[#F2EDE7] p-5 shadow-2xl sm:p-8">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <Link href="/dashboard" className="text-sm font-semibold text-[#4F735C]">← Dashboard</Link>
            <h1 className="mt-3 text-2xl font-semibold">{session.pathway === "PHQ8" ? "PHQ-8 questionnaire" : "Voice interview"}</h1>
            <p className="text-sm text-neutral-600">Session {session.id} · {session.status.replaceAll("_", " ")}</p>
          </div>
          <span className="rounded-full bg-white px-3 py-1 text-xs font-medium">Encrypted session</span>
        </header>

        <ErrorToast message={error} />
        {restartSessionId !== null && (
          <Link
            href={`/assessment/${restartSessionId}`}
            className="fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-full bg-[#4F735C] px-5 py-3 text-sm font-semibold text-white shadow-xl"
          >
            Continue to the restarted interview
          </Link>
        )}
        {notice && <p role="status" className="mt-5 rounded-xl bg-green-50 p-3 text-sm text-green-900">{notice}</p>}

        {isPaused && (
          <section className="mt-6 rounded-2xl bg-white p-5">
            <h2 className="font-semibold">This session is paused</h2>
            {safetyCheck?.crisisDetected && <CrisisBox guidance={safetyCheck.guidance} resources={safetyCheck.resources} />}
            {!safetyCheck?.crisisDetected && <p className="mt-2 text-sm text-neutral-600">Review support information before choosing whether to resume.</p>}
            <ResourceList resources={resources} />
            <button disabled={busy} onClick={() => void resume()} className="mt-4 rounded-full bg-[#4F735C] px-5 py-2.5 text-sm font-semibold text-white">Resume session</button>
          </section>
        )}

        {session.status === "DRAFT" && (
          <section className="mt-6 rounded-2xl bg-white p-5">
            <p>This session is a draft. Resume it to continue.</p>
            <button disabled={busy} onClick={() => void resume()} className="mt-4 rounded-full bg-[#4F735C] px-5 py-2.5 text-sm font-semibold text-white">Resume session</button>
          </section>
        )}

        {session.status === "ABANDONED" && (
          <p className="mt-6 rounded-2xl bg-white p-5">This session was abandoned and cannot be resumed.</p>
        )}

        {canWork && session.pathway === "VOICE" && (
          <div className="mt-6 space-y-5">
            <section className="rounded-2xl bg-white p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="font-semibold">Guided prompts</h2>
                {bank && <span className="text-xs text-neutral-500">Question bank {bank.version}</span>}
              </div>
              <p className="mt-1 text-sm text-neutral-600">{answeredCount} prompts answered{bank ? ` of ${totalThemes} themes` : ""}</p>
              <div className="mt-4 h-2 overflow-hidden rounded-full bg-neutral-200">
              <div className="h-full rounded-full bg-[#4F735C]" style={{ width: `${Math.min(100, (answeredCount / Math.max(1, totalThemes)) * 100)}%` }} />
              </div>
              {nextQuestion?.available && nextQuestion.question ? (
                <div className="mt-5 rounded-2xl bg-[#2F2F2F] p-5 text-white">
                  <p className="text-xs uppercase tracking-widest text-[#A7C0AC]">{nextQuestion.question.themeName}</p>
                  <h3 className="mt-2 text-xl font-medium">{nextQuestion.question.questionText}</h3>
                  <p className="mt-2 text-sm text-white/70">Speak naturally. Your continuous recording stays on this device until you upload and submit it after all prompts.</p>
                  <button disabled={busy || (!recorder.isRecording && !audioFile)} onClick={() => void answerCurrentQuestion()} className="mt-5 rounded-full bg-[#4F735C] px-5 py-2.5 text-sm font-semibold disabled:opacity-50">Mark answered · Next prompt</button>
                </div>
              ) : (
                <p className="mt-5 rounded-xl bg-green-50 p-4 text-sm text-green-900">All prompt themes are answered.</p>
              )}
            </section>

            <section className="rounded-2xl bg-white p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="font-semibold">Continuous microphone recording</h2>
                  <p className="text-sm text-neutral-600">The backend accepts mono PCM WAV, 16 kHz, 16-bit. Audio is converted to this format before upload.</p>
                </div>
                <span className="font-mono text-sm">{Math.floor(recorder.elapsedSeconds / 60)}:{String(recorder.elapsedSeconds % 60).padStart(2, "0")}</span>
              </div>
              {recorder.error && <p role="alert" className="mt-3 text-sm text-red-700">{recorder.error}</p>}
              <div className="mt-4 flex flex-wrap gap-2">
                {!recorder.isRecording && !recorder.recording && !audioFile && (
                  <button disabled={busy} onClick={() => void recorder.start().catch((caught: unknown) => setError(errorHandler(caught)))} className="rounded-full bg-[#4F735C] px-4 py-2.5 text-sm font-semibold text-white disabled:opacity-50">Start recording</button>
                )}
              </div>
              {audioFile && <p className="mt-3 text-sm text-green-800">Audio uploaded: {audioFile.filename} · {Math.ceil(audioFile.sizeBytes / 1024)} KiB · {audioFile.mimeType}</p>}
            </section>

            {turns.length > 0 && (
              <section className="rounded-2xl bg-white p-5">
                <h2 className="font-semibold">Answered prompts</h2>
                <ul className="mt-3 space-y-2">
                  {turns.map((turn) => <li key={turn.id} className="rounded-xl bg-[#F2EDE7] p-3 text-sm"><span className="font-semibold">Prompt {turn.turnNumber}:</span> {turn.questionText}</li>)}
                </ul>
              </section>
            )}

            {promptsComplete && hasVoiceRecording && (
              <div className="grid gap-3 sm:grid-cols-2">
                <button
                  disabled={busy}
                  onClick={() => void restartVoiceInterview()}
                  className="rounded-full border border-neutral-300 bg-white px-5 py-3 font-semibold disabled:opacity-60"
                >
                  Record again (restart interview)
                </button>
                <button
                  disabled={busy}
                  onClick={() => void submitVoiceInterview()}
                  className="rounded-full bg-[#2F2F2F] px-5 py-3 font-semibold text-white disabled:opacity-60"
                >
                  {busy ? "Uploading and preparing your result…" : "Upload and submit"}
                </button>
              </div>
            )}
          </div>
        )}

        {canWork && session.pathway === "PHQ8" && (
          <form onSubmit={submitPhq8} className="mt-6 space-y-5">
            <section className="rounded-2xl bg-white p-5">
              <p className="text-sm text-neutral-600">Over the last two weeks, how often have you been bothered by any of the following?</p>
              <div className="mt-4 space-y-5">
                {phq8Questions.map((question, index) => (
                  <fieldset key={question} className="rounded-xl bg-[#F2EDE7] p-4">
                    <legend className="px-1 text-sm font-semibold">{index + 1}. {question}</legend>
                    <div className="mt-3 grid gap-2 sm:grid-cols-2">
                      {phq8Options.map((option, score) => (
                        <label key={option} className={`flex cursor-pointer items-center gap-2 rounded-lg border p-3 text-sm ${phqAnswers[index] === score ? "border-[#4F735C] bg-[#4F735C]/10" : "border-neutral-200 bg-white"}`}>
                          <input type="radio" name={`phq-${index}`} checked={phqAnswers[index] === score} onChange={() => setPhqAnswers((current) => current.map((answer, answerIndex) => answerIndex === index ? score : answer))} />
                          {option}
                        </label>
                      ))}
                    </div>
                  </fieldset>
                ))}
              </div>
              {phqAnswers.every((answer) => answer !== null) && <p className="mt-4 text-sm font-medium">Current total: {phqTotal}/24</p>}
            </section>
            <button disabled={busy || phqAnswers.some((answer) => answer === null)} className="w-full rounded-full bg-[#4F735C] px-5 py-3 font-semibold text-white disabled:opacity-50">
              {busy ? "Saving and scoring…" : "Save answers and complete screening"}
            </button>
          </form>
        )}

        {canWork && (
          <section className="mt-6 rounded-2xl border border-[#4F735C]/20 bg-white p-5">
            <h2 className="font-semibold">Optional safety check</h2>
            <p className="mt-1 text-sm text-neutral-600">This text is used only for a separate safety check, not for screening scores. Do not include information you do not want processed.</p>
            <form onSubmit={submitSafetyText} className="mt-3 space-y-3">
              <textarea required maxLength={4000} value={safetyText} onChange={(event) => setSafetyText(event.target.value)} rows={3} className="w-full rounded-xl border border-neutral-300 bg-[#F2EDE7] p-3 text-sm" placeholder="Share an optional safety concern…" />
              <button disabled={busy || !safetyText.trim()} className="rounded-full border border-[#4F735C] px-4 py-2 text-sm font-semibold text-[#4F735C] disabled:opacity-50">Submit safety check</button>
            </form>
            {safetyCheck && (safetyCheck.crisisDetected
              ? <CrisisBox guidance={safetyCheck.guidance} resources={safetyCheck.resources} />
              : <p role="status" className="mt-3 text-sm text-green-800">The safety check did not flag this text. This is not a diagnosis.</p>)}
          </section>
        )}

        {isComplete && (
          <div className="mt-6">
            {result ? <AssessmentResultPanel result={result} /> : (
              <div className="rounded-2xl bg-white p-5">
                <p>{error ? "The result could not be loaded." : "Loading result…"}</p>
                {error && <button disabled={busy} onClick={() => void retryResult()} className="mt-3 rounded-full bg-[#4F735C] px-4 py-2 text-sm font-semibold text-white">Retry</button>}
              </div>
            )}
            <Link href="/dashboard" className="mt-4 inline-block rounded-full bg-[#4F735C] px-5 py-2.5 text-sm font-semibold text-white">Back to dashboard</Link>
          </div>
        )}

      </article>
    </main>
  );
}

export function AssessmentWorkspace({ sessionId }: { sessionId: number }) {
  return <RequireAuth><AssessmentWorkspaceContent sessionId={sessionId} /></RequireAuth>;
}
