import { api } from "@/lib/api";
import type { AssessmentResult } from "@/types/api.types";

export const resultsService = {
  getAssessment: (sessionId: number) =>
    api.get<AssessmentResult>(`/session/${sessionId}/assessment`),
  generateAssessment: (sessionId: number) =>
    api.post<AssessmentResult>(`/session/${sessionId}/assessment`),
};

