package com.bimodalpsyche.backend.assessment.service;

import com.bimodalpsyche.backend.assessment.repository.AssessmentAnalysisResultRepository;
import com.bimodalpsyche.backend.assessment.repository.AssessmentRepository;
import com.bimodalpsyche.backend.assessment.model.Assessment;
import com.bimodalpsyche.backend.assessment.model.Severity;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.MlAnalysisUnavailableException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.Phq8Answer;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.session.service.AudioStorageService;
import com.bimodalpsyche.backend.session.service.MlAnalysisClient;
import com.bimodalpsyche.backend.session.service.TextEncryptionService;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyBoolean;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.verifyNoInteractions;
import static org.mockito.Mockito.when;

class AssessmentAnalysisServiceTest {
    private final AssessmentSessionRepository sessionRepository = mock(AssessmentSessionRepository.class);
    private final SessionAudioFileRepository sessionAudioFileRepository =
            mock(SessionAudioFileRepository.class);
    private final AssessmentRepository assessmentRepository = mock(AssessmentRepository.class);
    private final AssessmentAnalysisResultRepository analysisResultRepository =
            mock(AssessmentAnalysisResultRepository.class);
    private final MlAnalysisClient mlAnalysisClient = mock(MlAnalysisClient.class);
    private final AudioStorageService audioStorageService = mock(AudioStorageService.class);
    private final TextEncryptionService encryptionService = mock(TextEncryptionService.class);
    private final Phq8AnswerRepository phq8AnswerRepository = mock(Phq8AnswerRepository.class);
    private final AssessmentAnalysisService service = new AssessmentAnalysisService(
            sessionRepository, sessionAudioFileRepository, assessmentRepository,
            analysisResultRepository, mlAnalysisClient,
            audioStorageService, encryptionService, phq8AnswerRepository);

    @Test
    void refusesToAnalyzeSessionWithoutAPathway() {
        AssessmentSession session = completedSession(null);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(21L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(assessmentRepository.findBySession_Id(21L)).thenReturn(Optional.empty());

        assertThrows(InvalidSessionStateException.class, () -> service.analyze(21L, "owner@example.test"));

        verifyNoInteractions(mlAnalysisClient);
    }

    @Test
    void voicePathwayRequestsCrisisSignalWithoutPersistingInsideInferenceCall() {
        AssessmentSession session = inProgressVoiceSession();
        SessionAudioFile audioFile = new SessionAudioFile();
        audioFile.setStoragePath("21/session-audio.enc");
        audioFile.setMimeType("audio/wav");
        MlAnalysisClient.MultimodalAnalysisResult result = new MlAnalysisClient.MultimodalAnalysisResult(
                8f, 0.3f, "LOW", "screening result", 8f, 8f, false, "early_model",
                "multimodal", "ok", Map.of(), null, null, "non-diagnostic", false, true);

        when(sessionAudioFileRepository.findBySession_Id(21L)).thenReturn(Optional.of(audioFile));
        when(audioStorageService.read("21/session-audio.enc")).thenReturn(new byte[]{1, 2, 3});
        when(mlAnalysisClient.analyzeMultimodal(any(byte[].class), any(), eq(true))).thenReturn(result);

        AssessmentAnalysisService.VoiceCompletionCheck resultState =
                service.analyzeVoiceForCompletion(21L, true);

        assertEquals(false, resultState.crisisDetected());
        assertEquals(true, resultState.crisisScreeningPerformed());
        assertEquals(result, resultState.analysisResult());
        verify(audioStorageService).read("21/session-audio.enc");
        verify(mlAnalysisClient).analyzeMultimodal(any(byte[].class), any(), eq(true));
        verify(assessmentRepository, never()).saveAndFlush(any(Assessment.class));
    }

    @Test
    void persistsVoiceAssessmentOnlyWhenFinalizationRequestsIt() {
        AssessmentSession session = inProgressVoiceSession();
        MlAnalysisClient.MultimodalAnalysisResult result = new MlAnalysisClient.MultimodalAnalysisResult(
                8f, 0.3f, "LOW", "screening result", 8f, 8f, false, "early_model",
                "multimodal", "ok", Map.of(), null, null, "non-diagnostic", false, true);
        when(assessmentRepository.saveAndFlush(any(Assessment.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));
        when(encryptionService.encrypt("screening result")).thenReturn("encrypted-result");

        service.saveVoiceAssessment(session, result);

        verify(assessmentRepository).saveAndFlush(any(Assessment.class));
        verify(analysisResultRepository).save(any());
    }

    @Test
    void voiceCrisisSignalWithholdsAssessmentUntilSessionIsResumed() {
        AssessmentSession session = inProgressVoiceSession();
        SessionAudioFile audioFile = new SessionAudioFile();
        audioFile.setStoragePath("21/session-audio.enc");
        MlAnalysisClient.MultimodalAnalysisResult result = new MlAnalysisClient.MultimodalAnalysisResult(
                8f, 0.3f, "LOW", "screening result", 8f, 8f, false, "early_model",
                "multimodal", "ok", Map.of(), null, null, "non-diagnostic", true, true);

        when(sessionAudioFileRepository.findBySession_Id(21L)).thenReturn(Optional.of(audioFile));
        when(audioStorageService.read("21/session-audio.enc")).thenReturn(new byte[]{1, 2, 3});
        when(mlAnalysisClient.analyzeMultimodal(any(byte[].class), any(), eq(true))).thenReturn(result);

        AssessmentAnalysisService.VoiceCompletionCheck resultState =
                service.analyzeVoiceForCompletion(21L, true);

        assertEquals(true, resultState.crisisDetected());
        assertEquals(true, resultState.crisisScreeningPerformed());
        verify(assessmentRepository, never()).saveAndFlush(any(Assessment.class));
        verify(analysisResultRepository, never()).save(any());
    }

    @Test
    void doesNotSaveAssessmentWhenCrisisScreeningCouldNotRun() {
        AssessmentSession session = inProgressVoiceSession();
        SessionAudioFile audioFile = new SessionAudioFile();
        audioFile.setStoragePath("21/session-audio.enc");
        MlAnalysisClient.MultimodalAnalysisResult result = new MlAnalysisClient.MultimodalAnalysisResult(
                8f, 0.3f, "LOW", "screening result", 8f, 8f, false, "early_model",
                "audio_only", "empty_asr", Map.of(), null, null, "non-diagnostic", false, false);

        when(sessionAudioFileRepository.findBySession_Id(21L)).thenReturn(Optional.of(audioFile));
        when(audioStorageService.read("21/session-audio.enc")).thenReturn(new byte[]{1, 2, 3});
        when(mlAnalysisClient.analyzeMultimodal(any(byte[].class), any(), eq(true))).thenReturn(result);

        assertThrows(MlAnalysisUnavailableException.class,
                () -> service.analyzeVoiceForCompletion(21L, true));

        verify(assessmentRepository, never()).saveAndFlush(any(Assessment.class));
        verify(analysisResultRepository, never()).save(any());
    }

    @Test
    void completedVoiceSessionCannotGenerateAnAssessmentWithoutCompletionScreening() {
        AssessmentSession session = completedSession(SessionPathway.VOICE);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(21L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(assessmentRepository.findBySession_Id(21L)).thenReturn(Optional.empty());

        assertThrows(InvalidSessionStateException.class,
                () -> service.analyze(21L, "owner@example.test"));

        verifyNoInteractions(mlAnalysisClient);
    }

    @Test
    void phq8PathwayScoresStoredAnswersWithoutCallingMl() {
        AssessmentSession session = completedSession(SessionPathway.PHQ8);
        List<Phq8Answer> answers = new java.util.ArrayList<>();
        for (int item = 1; item <= 8; item++) {
            Phq8Answer answer = new Phq8Answer();
            answer.setItemNumber(item);
            answer.setAnswerScoreEncrypted("answer-" + item);
            answers.add(answer);
            when(encryptionService.decrypt("answer-" + item)).thenReturn(Integer.toString((item - 1) % 4));
        }
        when(sessionRepository.findByIdAndUser_EmailForUpdate(21L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(assessmentRepository.findBySession_Id(21L)).thenReturn(Optional.empty());
        when(phq8AnswerRepository.findAllBySession_IdOrderByItemNumberAsc(21L)).thenReturn(answers);
        when(assessmentRepository.saveAndFlush(any(Assessment.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));
        when(analysisResultRepository.findAllByAssessment_IdOrderByIdAsc(null)).thenReturn(List.of());
        when(encryptionService.encrypt("Deterministic PHQ-8 total score: 12/24."))
                .thenReturn("encrypted-phq8-result");
        when(encryptionService.decrypt("encrypted-phq8-result"))
                .thenReturn("Deterministic PHQ-8 total score: 12/24.");

        AssessmentAnalysisService.AssessmentResponse response = service.analyze(21L, "owner@example.test");

        assertEquals(SessionPathway.PHQ8, response.pathway());
        assertEquals(12f, response.score());
        assertEquals(Severity.MODERATE, response.severity());
        verifyNoInteractions(mlAnalysisClient);
    }

    private AssessmentSession completedSession(SessionPathway pathway) {
        AssessmentSession session = new AssessmentSession();
        session.setId(21L);
        session.setStatus(SessionStatus.COMPLETED);
        session.setPathway(pathway);
        return session;
    }

    private AssessmentSession inProgressVoiceSession() {
        AssessmentSession session = new AssessmentSession();
        session.setId(21L);
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        return session;
    }
}
