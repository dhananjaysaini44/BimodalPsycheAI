import Link from "next/link";
import { Plus } from "lucide-react";

export function StartAssessmentButton() {
  return (
    <Link
      href="/assessment/new-session"
      className="inline-flex items-center gap-2 rounded-full bg-[#4F735C] px-4 py-2.5 text-xs font-semibold text-[#F2EDE7] shadow-sm transition-opacity hover:opacity-90"
    >
      <Plus className="h-3.5 w-3.5" />
      Create
    </Link>
  );
}

export default StartAssessmentButton;
