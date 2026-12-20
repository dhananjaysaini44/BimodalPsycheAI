"use client";

import { Mic, Square, RotateCcw } from "lucide-react";

export function RecordingControls() {
  return (
    <div className="flex items-center justify-center gap-2.5">
      <button
        type="button"
        className="inline-flex items-center gap-2 rounded-full bg-[#4F735C] px-4 py-2 text-xs font-semibold text-[#F2EDE7] transition-opacity hover:opacity-90"
      >
        <Mic className="h-3.5 w-3.5" />
        Record
      </button>
      <button
        type="button"
        className="inline-flex items-center gap-2 rounded-full border border-neutral-300 bg-white px-3.5 py-2 text-xs font-medium text-neutral-700 transition-colors hover:bg-neutral-100"
      >
        <Square className="h-3.5 w-3.5" />
        Stop
      </button>
      <button
        type="button"
        aria-label="Reset recording"
        className="inline-flex items-center justify-center rounded-full border border-neutral-300 bg-white p-2 text-neutral-700 transition-colors hover:bg-neutral-100"
      >
        <RotateCcw className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

export default RecordingControls;
