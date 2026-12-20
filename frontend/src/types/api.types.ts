export type SessionPathway = "VOICE" | "PHQ8";
export type AccountSecurityAction = "PASSWORD_CHANGE" | "ACCOUNT_DELETION";
export type SessionStatus =
  | "DRAFT"
  | "IN_PROGRESS"
  | "PAUSED"
  | "COMPLETED"
  | "ABANDONED";

export interface SessionResponse {
  id: number;
  status: SessionStatus;
  pathway: SessionPathway;
  currentTurnNumber: number;
  startedAt: string | null;
  lastActivityAt: string | null;
  completedAt: string | null;
  createdAt: string;
}

export interface CompletionResponse extends SessionResponse {
  crisisDetected: boolean;
  crisisScreeningPerformed: boolean;
  crisisGuidance: string | null;
  crisisResources: CrisisResource[];
}

export interface UserProfile {
  id: number;
  email: string;
  firstName: string;
  lastName: string | null;
  dateOfBirth: string;
  gender: "MALE" | "FEMALE" | "OTHERS";
  maritalStatus: "SINGLE" | "MARRIED" | "DIVORCED" | "WIDOWED";
  employmentType:
    | "STUDENT"
    | "SELF_EMPLOYED"
    | "EMPLOYED"
    | "UNEMPLOYED"
    | "OTHERS"
    | "RETIRED";
  createdAt: string;
  updatedAt: string;
}

export interface QuestionBank {
  version: string;
  variants: QuestionVariant[];
}

export interface QuestionVariant {
  id: number;
  themeCode: string;
  themeName: string;
  variantType: "LIGHT" | "DEEP";
  questionText: string;
}

export interface NextQuestion {
  available: boolean;
  conversationComplete: boolean;
  question: QuestionVariant | null;
}

export interface AnsweredQuestion {
  turnId: number;
  turnNumber: number;
  questionVariantId: number;
  themeCode: string;
  answeredAt: string;
}

export interface TurnHistory {
  id: number;
  turnNumber: number;
  questionText: string;
  responseType: string;
  responseText: string | null;
  sentimentScore: number | null;
  crisisDetected: boolean;
  crisisGuidance: string | null;
  crisisResources: CrisisResource[];
  createdAt: string;
}

export interface SessionAudio {
  id: number;
  filename: string;
  mimeType: string;
  sizeBytes: number;
  uploadedAt: string;
}

export interface Phq8Answers {
  sessionId: number;
  items: { itemNumber: number; answerScore: number | null }[];
  allowedScores: number[];
}

export interface AssessmentResult {
  id: number;
  sessionId: number;
  pathway: SessionPathway;
  score: number;
  probability: number | null;
  severity: string;
  explanation: string | null;
  analyses: { modality: string; score: number | null; probability: number | null }[];
  completedAt: string;
}

export interface CrisisResource {
  name: string;
  description: string;
  phone: string | null;
  url: string | null;
  country: string | null;
  resourceType: string | null;
}

export interface SafetyCheck {
  crisisDetected: boolean;
  sessionStatus: SessionStatus;
  guidance: string | null;
  resources: CrisisResource[];
}

export interface RegisterRequest {
  email: string;
  password: string;
  firstName: string;
  lastName: string;
  dateOfBirth: string;
  gender: UserProfile["gender"];
  maritalStatus: UserProfile["maritalStatus"];
  employmentType: UserProfile["employmentType"];
  termsAccepted: true;
  privacyPolicyAccepted: true;
}

export interface LoginResponse {
  message: string;
  token: string;
}
