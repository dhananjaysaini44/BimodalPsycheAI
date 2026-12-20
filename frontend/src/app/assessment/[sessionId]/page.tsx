"use client";

import { useParams } from "next/navigation";
import { AssessmentWorkspace } from "@/components/assessment/AssessmentWorkspace";

export default function AssessmentSessionPage() {
  const params = useParams<{ sessionId: string }>();
  const sessionId = Number(params.sessionId);
  if (!Number.isSafeInteger(sessionId) || sessionId <= 0) {
    return <main className="p-8">Invalid session id.</main>;
  }
  return <AssessmentWorkspace key={sessionId} sessionId={sessionId} />;
}
