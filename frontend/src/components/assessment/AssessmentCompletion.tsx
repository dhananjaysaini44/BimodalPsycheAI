import Link from "next/link";
import { CheckCircle2 } from "lucide-react";

export function AssessmentCompletion() {
  return (
    <section className="flex flex-wrap items-center justify-between gap-4 rounded-3xl bg-white/90 p-5 shadow-sm backdrop-blur-md">
      <div className="flex items-center gap-3">
        <CheckCircle2 className="h-5 w-5 text-[#4F735C]" />
        <div>
          <p className="text-sm font-semibold text-[#2F2F2F]">Ready when you are</p>
          <p className="text-xs text-[#2F2F2F]/65">
            Complete all prompts to generate your multimodal screening summary.
          </p>
        </div>
      </div>
      <Link
        href="/dashboard"
        className="rounded-full border border-[#2F2F2F]/20 bg-white px-4 py-2 text-xs font-semibold text-[#2F2F2F] transition-colors hover:bg-[#2F2F2F] hover:text-[#F2EDE7]"
      >
        Save & Exit
      </Link>
    </section>
  );
}

export default AssessmentCompletion;
