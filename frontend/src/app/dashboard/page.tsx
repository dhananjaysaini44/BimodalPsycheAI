import Link from "next/link";
import { LayoutDashboard, Mic, User, Sparkles } from "lucide-react";
import DashboardHeader from "@/components/dashboard/DashboardHeader";
import WelcomeSection from "@/components/dashboard/WelcomeSection";
import AssessmentOverview from "@/components/dashboard/AssessmentOverview";
import AssessmentCard from "@/components/dashboard/AssessmentCard";
import AssessmentHistory from "@/components/dashboard/AssessmentHistory";
import RecentActivity from "@/components/dashboard/RecentActivity";
import TiltCard3D from "@/components/dashboard/TiltCard3D";

export default function DashboardPage() {
  return (
    <div className="min-h-screen w-full bg-[#2F2F2F] p-3 text-[#2F2F2F] sm:p-5">
      <div className="mx-auto flex min-h-[calc(100vh-2.5rem)] w-full max-w-[1440px] flex-col gap-6 rounded-[2rem] border border-[#2F2F2F]/10 bg-[#F2EDE7] p-4 shadow-[0_24px_80px_rgba(0,0,0,0.35)] sm:p-7 lg:flex-row">
        {/* Left Sidebar */}
        <aside className="flex w-full shrink-0 flex-col justify-between rounded-3xl border border-[#2F2F2F]/10 bg-white/70 p-5 shadow-sm lg:w-60">
          <div>
            <Link href="/" className="mb-8 flex items-center gap-2.5 px-2">
              <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#4F735C] text-[#F2EDE7]">
                <Sparkles className="h-4 w-4" />
              </span>
              <span className="font-serif italic text-xl tracking-tight text-[#2F2F2F]">PsycheAI</span>
            </Link>

            <nav className="space-y-1.5 text-sm font-medium">
              <Link
                href="/dashboard"
                className="flex items-center gap-3 rounded-full bg-[#4F735C] px-4 py-2.5 text-[#F2EDE7]"
              >
                <LayoutDashboard className="h-4 w-4" />
                Dashboard
              </Link>
              <Link
                href="/assessment/new-session"
                className="flex items-center gap-3 rounded-full px-4 py-2.5 text-[#2F2F2F]/75 transition-colors hover:bg-[#2F2F2F]/5 hover:text-[#2F2F2F]"
              >
                <Mic className="h-4 w-4" />
                New Screening
              </Link>
              <Link
                href="/account"
                className="flex items-center gap-3 rounded-full px-4 py-2.5 text-[#2F2F2F]/75 transition-colors hover:bg-[#2F2F2F]/5 hover:text-[#2F2F2F]"
              >
                <User className="h-4 w-4" />
                Account
              </Link>
            </nav>
          </div>
        </aside>

        {/* Main Content */}
        <main className="flex flex-1 flex-col justify-between gap-6">
          <DashboardHeader />

          <div className="grid flex-1 gap-5 lg:grid-cols-3">
            <TiltCard3D delay={0.05} className="flex flex-col [&>*]:flex-1">
              <AssessmentOverview />
            </TiltCard3D>
            <TiltCard3D delay={0.12} className="flex flex-col [&>*]:flex-1">
              <RecentActivity />
            </TiltCard3D>
            <TiltCard3D delay={0.18} className="flex flex-col [&>*]:flex-1">
              <AssessmentCard />
            </TiltCard3D>
          </div>

          <TiltCard3D delay={0.24}>
            <WelcomeSection />
          </TiltCard3D>
          <TiltCard3D delay={0.3}>
            <AssessmentHistory />
          </TiltCard3D>
        </main>
      </div>
    </div>
  );
}
