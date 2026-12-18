import Link from "next/link";
import { Plus } from "lucide-react";

export function WelcomeSection() {
  return (
    <Link
      href="/assessment/new-session"
      className="flex min-h-[160px] flex-col items-center justify-center gap-2 rounded-3xl border border-dashed border-[#4F735C]/50 bg-white/50 p-6 text-center transition-colors hover:bg-white/80"
    >
      <span className="flex h-10 w-10 items-center justify-center rounded-full bg-[#4F735C] text-[#F2EDE7] shadow-sm">
        <Plus className="h-5 w-5" />
      </span>
      <span className="text-sm font-semibold text-[#2F2F2F]">
        Start New Screening
      </span>
      <span className="max-w-xs text-xs text-[#2F2F2F]/65">
        Begin a multimodal voice and text screening session
      </span>
    </Link>
  );
}

export default WelcomeSection;
