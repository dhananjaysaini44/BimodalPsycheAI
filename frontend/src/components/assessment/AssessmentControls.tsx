"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";

export function AssessmentControls() {
  return (
    <section className="flex flex-wrap items-center justify-between gap-3 rounded-3xl bg-white/90 p-4 shadow-sm backdrop-blur-md">
      <button
        type="button"
        className="inline-flex items-center gap-2 rounded-full border border-neutral-300 bg-white px-4 py-2 text-xs font-semibold text-neutral-800 transition-colors hover:bg-neutral-100"
      >
        <ChevronLeft className="h-4 w-4" />
        Previous
      </button>

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          className="rounded-full border border-neutral-300 bg-white px-4 py-2 text-xs font-semibold text-neutral-700 transition-colors hover:bg-neutral-100"
        >
          Skip
        </button>
        <button
          type="button"
          className="inline-flex items-center gap-2 rounded-full bg-[#4F735C] px-5 py-2 text-xs font-semibold text-[#F2EDE7] transition-opacity hover:opacity-90"
        >
          Next Prompt
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>
    </section>
  );
}

export default AssessmentControls;
