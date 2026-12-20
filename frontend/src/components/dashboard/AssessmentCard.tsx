import Link from "next/link";
import { Mic, MessageSquareText, ArrowUpRight } from "lucide-react";

export function AssessmentCard() {
  return (
    <section className="flex flex-col justify-between rounded-3xl border border-[#2F2F2F]/10 bg-white/75 p-6 text-[#2F2F2F] shadow-sm">
      <div>
        <div className="flex items-center justify-between">
          <span className="text-base font-semibold">Next Screening</span>
          <span className="rounded-full bg-[#F2EDE7] px-2.5 py-0.5 text-xs font-medium text-[#4F735C]">
            #PSY-204
          </span>
        </div>
        <p className="mt-2 text-xs leading-relaxed text-[#2F2F2F]/70">
          Combines acoustic prosody analysis and natural language understanding.
        </p>
        <div className="mt-4 flex flex-wrap gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F2EDE7] px-3 py-1 text-xs font-medium text-[#2F2F2F]">
            <Mic className="h-3.5 w-3.5 text-[#4F735C]" />
            Voice Analysis
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F2EDE7] px-3 py-1 text-xs font-medium text-[#2F2F2F]">
            <MessageSquareText className="h-3.5 w-3.5 text-[#4F735C]" />
            Text Analysis
          </span>
        </div>
      </div>

      <Link
        href="/assessment/demo-session"
        className="mt-5 inline-flex items-center justify-center gap-2 rounded-full border border-[#4F735C] bg-[#4F735C] px-4 py-2 text-xs font-semibold text-[#F2EDE7] transition-opacity hover:opacity-90"
      >
        Open Session
        <ArrowUpRight className="h-3.5 w-3.5" />
      </Link>
    </section>
  );
}

export default AssessmentCard;
