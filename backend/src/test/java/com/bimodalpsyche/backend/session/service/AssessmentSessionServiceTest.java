package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.assessment.service.AssessmentAnalysisService;
import com.bimodalpsyche.backend.crisis.dto.CrisisResourceResponse;
import com.bimodalpsyche.backend.crisis.service.CrisisEventService;
import com.bimodalpsyche.backend.crisis.service.CrisisSafetyService;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.MlAnalysisUnavailableException;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.question.model.QuestionBankVersion;
import com.bimodalpsyche.backend.question.repository.QuestionBankVersionRepository;
import com.bimodalpsyche.backend.user.model.User;
import com.bimodalpsyche.backend.user.repository.UserRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.transaction.TransactionStatus;
import org.springframework.transaction.support.TransactionCallback;
import org.springframework.transaction.support.TransactionOperations;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.mockito.ArgumentMatchers.anyBoolean;

@ExtendWith(MockitoExtension.class)
class AssessmentSessionServiceTest {
    private static final String EMAIL = "person@example.com";
    private final TransactionOperations transactions = new TransactionOperations() {
        @Override
        public <T> T execute(TransactionCallback<T> action) {
            return action.doInTransaction(org.mockito.Mockito.mock(TransactionStatus.class));
        }
    };

    @Mock
    private AssessmentSessionRepository sessionRepository;

    @Mock
    private UserRepository userRepository;

    @Mock
    private SessionQuestionService sessionQuestionService;

    @Mock
    private QuestionBankVersionRepository questionBankVersionRepository;

    @Mock
    private Phq8AnswerRepository phq8AnswerRepository;

    @Mock
    private SessionAudioFileRepository sessionAudioFileRepository;

    @Mock
    private CrisisEventRepository crisisEventRepository;

    @Mock
    private AssessmentAnalysisService assessmentAnalysisService;

    @Mock
    private CrisisEventService crisisEventService;

    @Mock
    private CrisisSafetyService crisisSafetyService;

    private AssessmentSessionService service;

    @BeforeEach
    void setUp() {
        service = new AssessmentSessionService(sessionRepository, userRepository, sessionQuestionService,
                questionBankVersionRepository, phq8AnswerRepository, sessionAudioFileRepository,
                crisisEventRepository, assessmentAnalysisService, crisisEventService, crisisSafetyService,
                transactions,
                "v1", "v1");
    }

    @Test
    void startsSessionWithoutHistoryPrerequisites() {
        User user = eligibleUser();
        AssessmentSession session = new AssessmentSession();
        session.setStatus(SessionStatus.IN_PROGRESS);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findFirstByUser_IdAndStatusInOrderByCreatedAtDesc(
                eq(user.getId()), any())).thenReturn(Optional.empty());
        when(questionBankVersionRepository.findFirstByActiveTrueOrderByIdDesc())
                .thenReturn(Optional.of(new QuestionBankVersion()));
        when(sessionRepository.saveAndFlush(any(AssessmentSession.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        AssessmentSessionService.SessionResponse response = service.start(EMAIL, SessionPathway.VOICE);

        assertEquals(SessionStatus.IN_PROGRESS, response.status());
        assertEquals(SessionPathway.VOICE, response.pathway());
        verify(sessionRepository).saveAndFlush(any(AssessmentSession.class));
    }

    @Test
    void startsPhq8SessionWithoutPinningConversationalQuestionBank() {
        User user = eligibleUser();
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findFirstByUser_IdAndStatusInOrderByCreatedAtDesc(
                eq(user.getId()), any())).thenReturn(Optional.empty());
        when(sessionRepository.saveAndFlush(any(AssessmentSession.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        AssessmentSessionService.SessionResponse response = service.start(EMAIL, SessionPathway.PHQ8);

        assertEquals(SessionPathway.PHQ8, response.pathway());
        verify(questionBankVersionRepository, never()).findFirstByActiveTrueOrderByIdDesc();
    }

    @Test
    void refusesToCompleteUntilAllQuestionThemesAreAnswered() {
        User user = eligibleUser();
        AssessmentSession session = new AssessmentSession();
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(false);

        assertThrows(InvalidSessionStateException.class, () -> service.complete(31L, EMAIL));

        verify(sessionRepository, never()).saveAndFlush(any(AssessmentSession.class));
    }

    @Test
    void refusesToCompleteVoiceSessionUntilSingleInterviewAudioIsUploaded() {
        User user = eligibleUser();
        AssessmentSession session = new AssessmentSession();
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(true);

        assertThrows(InvalidSessionStateException.class, () -> service.complete(31L, EMAIL));

        verify(sessionAudioFileRepository).findBySession_Id(31L);
        verify(sessionRepository, never()).saveAndFlush(any(AssessmentSession.class));
    }

    @Test
    void pausesVoiceSessionAndWithholdsAssessmentWhenTranscriptIsFlagged() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.IN_PROGRESS);
        CrisisResourceResponse resource =
                new CrisisResourceResponse("Helpline", "Support", "123", null, "Test", "HELPLINE");
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(true);
        when(sessionAudioFileRepository.findBySession_Id(31L)).thenReturn(Optional.of(new SessionAudioFile()));
        when(crisisEventRepository.existsBySession_IdAndDetectionType(
                31L, CrisisEventService.VOICE_TRANSCRIPT_DETECTION_TYPE)).thenReturn(false);
        when(assessmentAnalysisService.analyzeVoiceForCompletion(31L, true))
                .thenReturn(voiceCheck(true, true));
        when(crisisSafetyService.getActiveResources()).thenReturn(List.of(resource));
        when(crisisEventService.pauseForVoiceTranscript(31L, EMAIL, true)).thenReturn(SessionStatus.PAUSED);

        AssessmentSessionService.CompletionResponse response = service.complete(31L, EMAIL);

        assertEquals(SessionStatus.PAUSED, response.status());
        assertEquals(true, response.crisisDetected());
        assertEquals(true, response.crisisScreeningPerformed());
        assertEquals(1, response.crisisResources().size());
        assertEquals(null, response.completedAt());
        verify(crisisEventService).pauseForVoiceTranscript(31L, EMAIL, true);
        verify(sessionRepository, never()).saveAndFlush(any(AssessmentSession.class));
    }

    @Test
    void completesVoiceSessionOnlyAfterTranscriptWasScreened() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.IN_PROGRESS);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(true);
        when(sessionAudioFileRepository.findBySession_Id(31L)).thenReturn(Optional.of(new SessionAudioFile()));
        when(crisisEventRepository.existsBySession_IdAndDetectionType(
                31L, CrisisEventService.VOICE_TRANSCRIPT_DETECTION_TYPE)).thenReturn(false);
        when(assessmentAnalysisService.analyzeVoiceForCompletion(31L, true))
                .thenReturn(voiceCheck(false, true));
        when(sessionRepository.saveAndFlush(session)).thenReturn(session);

        AssessmentSessionService.CompletionResponse response = service.complete(31L, EMAIL);

        assertEquals(SessionStatus.COMPLETED, response.status());
        assertEquals(false, response.crisisDetected());
        assertEquals(true, response.crisisScreeningPerformed());
        verify(assessmentAnalysisService).saveVoiceAssessment(session, voiceCheck(false, true).analysisResult());
        verify(sessionRepository).saveAndFlush(session);
    }

    @Test
    void doesNotFinalizeVoiceSessionWhenTranscriptCouldNotBeScreened() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.IN_PROGRESS);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(true);
        when(sessionAudioFileRepository.findBySession_Id(31L)).thenReturn(Optional.of(new SessionAudioFile()));
        when(crisisEventRepository.existsBySession_IdAndDetectionType(
                31L, CrisisEventService.VOICE_TRANSCRIPT_DETECTION_TYPE)).thenReturn(false);
        when(assessmentAnalysisService.analyzeVoiceForCompletion(31L, true))
                .thenThrow(new MlAnalysisUnavailableException(
                        "No ASR transcript was available for crisis screening."));

        assertThrows(MlAnalysisUnavailableException.class, () -> service.complete(31L, EMAIL));

        verify(sessionRepository, never()).saveAndFlush(any(AssessmentSession.class));
    }

    @Test
    void doesNotRescreenVoiceRecordingAfterUserResumesFromTranscriptFlag() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.IN_PROGRESS);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(sessionQuestionService.hasCompletedQuestionBank(session)).thenReturn(true);
        when(sessionAudioFileRepository.findBySession_Id(31L)).thenReturn(Optional.of(new SessionAudioFile()));
        when(crisisEventRepository.existsBySession_IdAndDetectionType(
                31L, CrisisEventService.VOICE_TRANSCRIPT_DETECTION_TYPE)).thenReturn(true);
        when(assessmentAnalysisService.analyzeVoiceForCompletion(31L, false))
                .thenReturn(voiceCheck(false, false));
        when(sessionRepository.saveAndFlush(session)).thenReturn(session);

        AssessmentSessionService.CompletionResponse response = service.complete(31L, EMAIL);

        assertEquals(SessionStatus.COMPLETED, response.status());
        assertEquals(false, response.crisisDetected());
        assertEquals(true, response.crisisScreeningPerformed());
        verify(assessmentAnalysisService).analyzeVoiceForCompletion(31L, false);
    }

    @Test
    void requiresResumeAfterCrisisBeforeCompletingPausedSession() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.PAUSED);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_EmailForUpdate(31L, EMAIL)).thenReturn(Optional.of(session));
        when(crisisEventRepository.existsBySession_IdAndResolvedAtIsNull(31L)).thenReturn(true);

        assertThrows(InvalidSessionStateException.class, () -> service.complete(31L, EMAIL));

        verify(assessmentAnalysisService, never()).analyzeVoiceForCompletion(any(), anyBoolean());
    }

    @Test
    void resumeResolvesPendingCrisisEventsBeforeReturningToInProgress() {
        User user = eligibleUser();
        AssessmentSession session = voiceSession(SessionStatus.PAUSED);
        var event = new com.bimodalpsyche.backend.crisis.model.CrisisEvent();
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(sessionRepository.findByIdAndUser_Id(31L, user.getId())).thenReturn(Optional.of(session));
        when(crisisEventRepository.findAllBySession_IdAndResolvedAtIsNull(31L)).thenReturn(List.of(event));
        when(sessionRepository.saveAndFlush(session)).thenReturn(session);

        AssessmentSessionService.SessionResponse response = service.resume(31L, EMAIL);

        assertEquals(SessionStatus.IN_PROGRESS, response.status());
        if (event.getResolvedAt() == null) {
            throw new AssertionError("Resume must acknowledge pending crisis events.");
        }
    }

    private AssessmentSession voiceSession(SessionStatus status) {
        AssessmentSession session = new AssessmentSession();
        session.setId(31L);
        session.setStatus(status);
        session.setPathway(SessionPathway.VOICE);
        session.setCurrentTurnNumber(7);
        return session;
    }

    private User eligibleUser() {
        User user = new User();
        user.setId(17L);
        user.setEmail(EMAIL);
        user.setTermsVersion("v1");
        user.setTermsAcceptedAt(LocalDateTime.now());
        user.setPrivacyPolicyVersion("v1");
        user.setPrivacyPolicyAcceptedAt(LocalDateTime.now());
        return user;
    }

    private AssessmentAnalysisService.VoiceCompletionCheck voiceCheck(
            boolean crisisDetected, boolean screeningPerformed) {
        var result = new com.bimodalpsyche.backend.session.service.MlAnalysisClient.MultimodalAnalysisResult(
                8f, 0.3f, "LOW", "screening result", 8f, 8f, false, "early_model",
                "multimodal", "ok", java.util.Map.of(), null, null, "non-diagnostic",
                crisisDetected, screeningPerformed);
        return new AssessmentAnalysisService.VoiceCompletionCheck(
                crisisDetected, screeningPerformed, result);
    }
}
