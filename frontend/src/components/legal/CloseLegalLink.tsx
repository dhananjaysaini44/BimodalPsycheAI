import Link from "next/link";
import { X } from "lucide-react";

export function CloseLegalLink({ documentName }: { documentName: string }) {
  return (
    <Link
      href="/"
      aria-label={`Close ${documentName} and return home`}
      title="Close and return home"
      className="fixed right-5 top-24 z-[60] inline-flex h-11 w-11 items-center justify-center rounded-full border border-[#2F2F2F]/20 bg-[#F2EDE7] text-[#2F2F2F] shadow-lg transition-colors hover:bg-white focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#4F735C]"
    >
      <X aria-hidden="true" className="h-5 w-5" />
    </Link>
  );
}
