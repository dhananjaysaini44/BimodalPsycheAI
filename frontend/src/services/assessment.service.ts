import { ApiError, api } from "@/lib/api";
import type {
  AnsweredQuestion,
  CompletionResponse,
  CrisisResource,
  NextQuestion,
  Phq8Answers,
  QuestionBank,
  SafetyCheck,
  SessionAudio,
  SessionPathway,
  SessionResponse,
  TurnHistory,
} from "@/types/api.types";

export const assessmentService = {
  startSession: (pathway: SessionPathway) =>
    api.post<SessionResponse>("/session/start", { pathway }),

  async getDraft() {
    try {
      return (await api.get<SessionResponse | undefined>("/session/draft")) ?? null;
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      throw error;
    }
  },

  listSessions: () => api.get<SessionResponse[]>("/session"),
  getSession: (id: number) => api.get<SessionResponse>(`/session/${id}`),
  resumeSession: (id: number) =>
    api.post<SessionResponse>(`/session/resume/${id}`),
  completeSession: (id: number) =>
    api.post<CompletionResponse>(`/session/complete/${id}`),
  abandonSession: (id: number) =>
    api.post<SessionResponse>(`/session/abandon/${id}`),
  deleteSession: (id: number) => api.delete<void>(`/session/${id}`),

  getActiveQuestionBank: () => api.get<QuestionBank>("/questions/active"),
  getNextQuestion: (id: number) =>
    api.get<NextQuestion>(`/session/${id}/question/next`),
  answerQuestion: (id: number, questionVariantId: number) =>
    api.post<AnsweredQuestion>(`/session/${id}/question/answer`, {
      questionVariantId,
    }),
  getTurns: (id: number) =>
    api.get<TurnHistory[]>(`/session/${id}/turns`),
  submitTextTurn: (id: number, questionVariantId: number, responseText: string) =>
    api.post(`/session/${id}/turns`, { questionVariantId, responseText }),

  async getAudio(id: number) {
    try {
      return await api.get<SessionAudio>(`/session/${id}/audio`);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null;
      throw error;
    }
  },
  uploadAudio: (id: number, wav: Blob) => {
    const form = new FormData();
    form.append("file", wav, `session-${id}.wav`);
    return api.upload<SessionAudio>(`/session/${id}/audio`, form);
  },

  getPhq8Answers: (id: number) =>
    api.get<Phq8Answers>(`/session/${id}/phq8/answers`),
  savePhq8Answers: (id: number, answers: number[]) =>
    api.put<Phq8Answers>(`/session/${id}/phq8/answers`, { answers }),

  submitSafetyText: (id: number, text: string) =>
    api.post<SafetyCheck>(`/session/${id}/crisis`, { text }),
  getCrisisResources: () =>
    api.get<CrisisResource[]>("/crisis/resources"),
};

