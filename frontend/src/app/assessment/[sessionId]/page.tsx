import AssessmentHeader from "@/components/assessment/AssessmentHeader";
import AssessmentProgress from "@/components/assessment/AssessmentProgress";
import ConversationPanel from "@/components/assessment/ConversationPanel";
import ResponsePreview from "@/components/assessment/ResponsePreview";
import AssessmentControls from "@/components/assessment/AssessmentControls";
import AssessmentCompletion from "@/components/assessment/AssessmentCompletion";
import TiltCard3D from "@/components/dashboard/TiltCard3D";

export default async function AssessmentSessionPage({
  params,
}: {
  params: Promise<{ sessionId: string }>;
}) {
  const { sessionId } = await params;

  return (
    <div className="min-h-screen w-full bg-[#2F2F2F] p-3 text-[#2F2F2F] sm:p-5">
      <main className="mx-auto flex max-w-5xl flex-col gap-5 rounded-[2rem] border border-[#2F2F2F]/10 bg-[#F2EDE7] p-4 shadow-[0_24px_80px_rgba(0,0,0,0.35)] sm:p-6">
        <TiltCard3D delay={0.05}>
          <AssessmentHeader sessionId={sessionId} />
        </TiltCard3D>
        <TiltCard3D delay={0.1}>
          <AssessmentProgress />
        </TiltCard3D>
        <TiltCard3D delay={0.16}>
          <ConversationPanel />
        </TiltCard3D>
        <TiltCard3D delay={0.22}>
          <ResponsePreview />
        </TiltCard3D>
        <TiltCard3D delay={0.28}>
          <AssessmentControls />
        </TiltCard3D>
        <TiltCard3D delay={0.34}>
          <AssessmentCompletion />
        </TiltCard3D>
      </main>
    </div>
  );
}
