"use client";

import Link from "next/link";
import { Search, Bell, User } from "lucide-react";
import { StartAssessmentButton } from "./StartAssessmentButton";

export function DashboardHeader() {
  return (
    <header className="flex flex-wrap items-center justify-between gap-4">
      <div>
        <h1 className="font-serif italic text-3xl tracking-tight text-[#2F2F2F] sm:text-4xl">
          Welcome back to PsycheAI
        </h1>
        <p className="text-xs text-[#2F2F2F]/65">Research Screening Workspace</p>
      </div>

      <div className="flex items-center gap-2.5">
        <StartAssessmentButton />
        <button
          type="button"
          aria-label="Search"
          className="flex h-10 w-10 items-center justify-center rounded-full border border-[#2F2F2F]/10 bg-white/80 text-[#2F2F2F] shadow-sm transition-colors hover:bg-white"
        >
          <Search className="h-4 w-4" />
        </button>
        <button
          type="button"
          aria-label="Notifications"
          className="flex h-10 w-10 items-center justify-center rounded-full border border-[#2F2F2F]/10 bg-white/80 text-[#2F2F2F] shadow-sm transition-colors hover:bg-white"
        >
          <Bell className="h-4 w-4" />
        </button>
        <Link
          href="/account"
          aria-label="Account"
          className="flex h-10 w-10 items-center justify-center rounded-full bg-[#2F2F2F] text-[#F2EDE7] shadow-sm transition-opacity hover:opacity-90"
        >
          <User className="h-4 w-4" />
        </Link>
      </div>
    </header>
  );
}

export default DashboardHeader;
