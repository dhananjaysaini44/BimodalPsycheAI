import Link from "next/link";
import { ArrowLeft, ShieldCheck } from "lucide-react";

export function AssessmentHeader({ sessionId = "new-session" }: { sessionId?: string }) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-4 rounded-3xl bg-white/90 px-5 py-4 shadow-sm backdrop-blur-md">
      <div className="flex items-center gap-3">
        <Link
          href="/dashboard"
          className="inline-flex items-center gap-2 rounded-full bg-neutral-100 px-3.5 py-1.5 text-xs font-medium text-neutral-700 transition-colors hover:bg-neutral-200 hover:text-neutral-900"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Dashboard
        </Link>
        <div>
          <p className="text-sm font-semibold text-neutral-900">Multimodal Screening</p>
          <p className="text-xs text-neutral-500">Session: {sessionId}</p>
        </div>
      </div>

      <span className="inline-flex items-center gap-1.5 rounded-full bg-[#4F735C] px-3.5 py-1.5 text-xs font-medium text-[#F2EDE7]">
        <ShieldCheck className="h-3.5 w-3.5" />
        Encrypted Session
      </span>
    </header>
  );
}

export default AssessmentHeader;
