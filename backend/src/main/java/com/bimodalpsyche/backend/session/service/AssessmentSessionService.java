package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.auth.exception.LegalConsentRequiredException;
import com.bimodalpsyche.backend.assessment.service.AssessmentAnalysisService;
import com.bimodalpsyche.backend.crisis.dto.CrisisResourceResponse;
import com.bimodalpsyche.backend.crisis.service.CrisisEventService;
import com.bimodalpsyche.backend.crisis.service.CrisisSafetyService;
import com.bimodalpsyche.backend.session.exception.ActiveSessionExistsException;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.question.repository.QuestionBankVersionRepository;
import com.bimodalpsyche.backend.user.model.User;
import com.bimodalpsyche.backend.user.repository.UserRepository;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.security.core.userdetails.UsernameNotFoundException;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionOperations;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

@Service
public class AssessmentSessionService {
    private static final List<SessionStatus> UNFINISHED_STATUSES =
            List.of(SessionStatus.DRAFT, SessionStatus.IN_PROGRESS, SessionStatus.PAUSED);

    private final AssessmentSessionRepository sessionRepository;
    private final UserRepository userRepository;
    private final SessionQuestionService sessionQuestionService;
    private final QuestionBankVersionRepository questionBankVersionRepository;
    private final Phq8AnswerRepository phq8AnswerRepository;
    private final SessionAudioFileRepository sessionAudioFileRepository;
    private final CrisisEventRepository crisisEventRepository;
    private final AssessmentAnalysisService assessmentAnalysisService;
    private final CrisisEventService crisisEventService;
    private final CrisisSafetyService crisisSafetyService;
    private final String termsVersion;
    private final String privacyPolicyVersion;
    private final TransactionOperations transactions;

    public AssessmentSessionService(
            AssessmentSessionRepository sessionRepository,
            UserRepository userRepository,
            SessionQuestionService sessionQuestionService,
            QuestionBankVersionRepository questionBankVersionRepository,
            Phq8AnswerRepository phq8AnswerRepository,
            SessionAudioFileRepository sessionAudioFileRepository,
            CrisisEventRepository crisisEventRepository,
            AssessmentAnalysisService assessmentAnalysisService,
            CrisisEventService crisisEventService,
            CrisisSafetyService crisisSafetyService,
            TransactionOperations transactions,
            @Value("${app.legal.terms-version}") String termsVersion,
            @Value("${app.legal.privacy-policy-version}") String privacyPolicyVersion) {
        this.sessionRepository = sessionRepository;
        this.userRepository = userRepository;
        this.sessionQuestionService = sessionQuestionService;
        this.questionBankVersionRepository = questionBankVersionRepository;
        this.phq8AnswerRepository = phq8AnswerRepository;
        this.sessionAudioFileRepository = sessionAudioFileRepository;
        this.crisisEventRepository = crisisEventRepository;
        this.assessmentAnalysisService = assessmentAnalysisService;
        this.crisisEventService = crisisEventService;
        this.crisisSafetyService = crisisSafetyService;
        this.transactions = transactions;
        this.termsVersion = termsVersion;
        this.privacyPolicyVersion = privacyPolicyVersion;
    }

    @Transactional
    public SessionResponse start(String email, SessionPathway pathway) {
        if (pathway == null) {
            throw new InvalidSessionStateException("Select either the VOICE or PHQ8 pathway.");
        }
        User user = lockUser(email);
        requireCurrentConsent(user);

        if (findUnfinished(user.getId()).isPresent()) {
            throw new ActiveSessionExistsException(
                    "An unfinished session already exists. Resume or abandon it before starting another.");
        }

        LocalDateTime now = LocalDateTime.now();
        AssessmentSession session = new AssessmentSession();
        session.setUser(user);
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(pathway);
        session.setCurrentTurnNumber(0);
        if (pathway == SessionPathway.VOICE) {
            session.setQuestionBankVersion(questionBankVersionRepository.findFirstByActiveTrueOrderByIdDesc()
                    .orElseThrow(() -> new IllegalStateException("No active question bank is configured")));
        }
        session.setStartedAt(now);
        session.setLastActivityAt(now);

        return SessionResponse.from(sessionRepository.saveAndFlush(session));
    }

    @Transactional(readOnly = true)
    public Optional<SessionResponse> findUnfinished(String email) {
        User user = userRepository.findByEmail(email)
                .orElseThrow(() -> new UsernameNotFoundException("User not found"));
        return findUnfinished(user.getId()).map(SessionResponse::from);
    }

    @Transactional(readOnly = true)
    public List<SessionResponse> findAll(String email) {
        User user = userRepository.findByEmail(email)
                .orElseThrow(() -> new UsernameNotFoundException("User not found"));
        return sessionRepository.findAllByUser_IdOrderByCreatedAtDesc(user.getId()).stream()
                .map(SessionResponse::from)
                .toList();
    }

    @Transactional(readOnly = true)
    public SessionResponse get(Long sessionId, String email) {
        User user = userRepository.findByEmail(email)
                .orElseThrow(() -> new UsernameNotFoundException("User not found"));
        return getOwnedSession(sessionId, user.getId()).map(SessionResponse::from)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
    }

    @Transactional
    public SessionResponse resume(Long sessionId, String email) {
        User user = lockUser(email);
        requireCurrentConsent(user);

        AssessmentSession session = getOwnedSession(sessionId, user.getId())
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));

        if (session.getStatus() == SessionStatus.IN_PROGRESS) {
            session.setLastActivityAt(LocalDateTime.now());
            return SessionResponse.from(sessionRepository.saveAndFlush(session));
        }
        if (session.getStatus() != SessionStatus.DRAFT && session.getStatus() != SessionStatus.PAUSED) {
            throw new InvalidSessionStateException("Only an unfinished session can be resumed.");
        }

        LocalDateTime now = LocalDateTime.now();
        crisisEventRepository.findAllBySession_IdAndResolvedAtIsNull(sessionId)
                .forEach(event -> event.setResolvedAt(now));
        session.setStatus(SessionStatus.IN_PROGRESS);
        if (session.getStartedAt() == null) session.setStartedAt(now);
        session.setLastActivityAt(now);
        return SessionResponse.from(sessionRepository.saveAndFlush(session));
    }

    public CompletionResponse complete(Long sessionId, String email) {
        CompletionPreparation preparation = transactions.execute(
                status -> prepareCompletion(sessionId, email));
        if (preparation == null) {
            throw new IllegalStateException("Session completion preparation returned no result.");
        }

        AssessmentAnalysisService.VoiceCompletionCheck voiceCheck =
                preparation.pathway() == SessionPathway.VOICE
                        ? assessmentAnalysisService.analyzeVoiceForCompletion(
                                sessionId, !preparation.previouslyFlagged())
                        : null;

        CompletionResponse response = transactions.execute(
                status -> finalizeCompletion(sessionId, email, preparation, voiceCheck));
        if (response == null) {
            throw new IllegalStateException("Session completion returned no result.");
        }
        return response;
    }

    private CompletionPreparation prepareCompletion(Long sessionId, String email) {
        lockUser(email);
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        validateCompletion(session, sessionId);
        boolean previouslyFlagged = session.getPathway() == SessionPathway.VOICE
                && crisisEventRepository.existsBySession_IdAndDetectionType(
                        sessionId, CrisisEventService.VOICE_TRANSCRIPT_DETECTION_TYPE);
        return new CompletionPreparation(session.getPathway(), previouslyFlagged);
    }

    private CompletionResponse finalizeCompletion(
            Long sessionId,
            String email,
            CompletionPreparation preparation,
            AssessmentAnalysisService.VoiceCompletionCheck voiceCheck) {
        lockUser(email);
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        validateCompletion(session, sessionId);
        if (session.getPathway() != preparation.pathway()) {
            throw new InvalidSessionStateException("The session pathway changed during completion.");
        }

        boolean crisisScreeningPerformed = false;
        if (session.getPathway() == SessionPathway.VOICE) {
            if (voiceCheck == null) {
                throw new IllegalStateException("VOICE completion requires an analysis result.");
            }
            crisisScreeningPerformed = preparation.previouslyFlagged()
                    || voiceCheck.crisisScreeningPerformed();
            if (voiceCheck.crisisDetected()) {
                List<CrisisResourceResponse> resources = crisisSafetyService.getActiveResources();
                SessionStatus status = crisisEventService.pauseForVoiceTranscript(
                        sessionId, email, !resources.isEmpty());
                session.setStatus(status);
                return CompletionResponse.from(
                        session, true, true, CrisisSafetyService.CRISIS_GUIDANCE, resources);
            }
            assessmentAnalysisService.saveVoiceAssessment(session, voiceCheck.analysisResult());
        }

        LocalDateTime now = LocalDateTime.now();
        session.setStatus(SessionStatus.COMPLETED);
        session.setCompletedAt(now);
        session.setLastActivityAt(now);
        sessionRepository.saveAndFlush(session);
        return CompletionResponse.from(
                session, false, crisisScreeningPerformed, null, List.of());
    }

    private void validateCompletion(AssessmentSession session, Long sessionId) {
        if (session.getStatus() != SessionStatus.IN_PROGRESS && session.getStatus() != SessionStatus.PAUSED) {
            throw new InvalidSessionStateException("Only an in-progress session can be completed.");
        }
        if (session.getStatus() == SessionStatus.PAUSED
                && crisisEventRepository.existsBySession_IdAndResolvedAtIsNull(sessionId)) {
            throw new InvalidSessionStateException(
                    "Resume the session after reviewing crisis support before completing it.");
        }
        boolean completePathway = switch (session.getPathway()) {
            case VOICE -> sessionQuestionService.hasCompletedQuestionBank(session);
            case PHQ8 -> phq8AnswerRepository.countBySession_Id(sessionId) == 8;
            case null -> false;
        };
        if (!completePathway) {
            String message = session.getPathway() == SessionPathway.PHQ8
                    ? "Submit all eight PHQ-8 answers before completing the session."
                    : "Answer one question from every active question theme before completing the session.";
            throw new InvalidSessionStateException(message);
        }
        if (session.getPathway() == SessionPathway.VOICE
                && sessionAudioFileRepository.findBySession_Id(sessionId).isEmpty()) {
            throw new InvalidSessionStateException(
                    "Upload the complete interview audio before completing the session.");
        }
    }

    private record CompletionPreparation(SessionPathway pathway, boolean previouslyFlagged) {
    }

    @Transactional
    public SessionResponse abandon(Long sessionId, String email) {
        User user = lockUser(email);
        AssessmentSession session = getOwnedSession(sessionId, user.getId())
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));

        if (!UNFINISHED_STATUSES.contains(session.getStatus())) {
            throw new InvalidSessionStateException("Only an unfinished session can be abandoned.");
        }

        session.setStatus(SessionStatus.ABANDONED);
        session.setLastActivityAt(LocalDateTime.now());
        return SessionResponse.from(sessionRepository.saveAndFlush(session));
    }

    private User lockUser(String email) {
        return userRepository.findByEmailForUpdate(email)
                .orElseThrow(() -> new UsernameNotFoundException("User not found"));
    }

    private void requireCurrentConsent(User user) {
        boolean hasCurrentTerms = user.getTermsAcceptedAt() != null
                && Objects.equals(user.getTermsVersion(), termsVersion);
        boolean hasCurrentPrivacyPolicy = user.getPrivacyPolicyAcceptedAt() != null
                && Objects.equals(user.getPrivacyPolicyVersion(), privacyPolicyVersion);

        if (!hasCurrentTerms || !hasCurrentPrivacyPolicy) {
            throw new LegalConsentRequiredException(
                    "Accept the current Terms of Service and Privacy Policy before starting or resuming a session.");
        }
    }

    private Optional<AssessmentSession> findUnfinished(Long userId) {
        return sessionRepository.findFirstByUser_IdAndStatusInOrderByCreatedAtDesc(
                userId, UNFINISHED_STATUSES);
    }

    private Optional<AssessmentSession> getOwnedSession(Long sessionId, Long userId) {
        return sessionRepository.findByIdAndUser_Id(sessionId, userId);
    }

    public record SessionResponse(
            Long id,
            SessionStatus status,
            SessionPathway pathway,
            int currentTurnNumber,
            LocalDateTime startedAt,
            LocalDateTime lastActivityAt,
            LocalDateTime completedAt,
            LocalDateTime createdAt) {
        private static SessionResponse from(AssessmentSession session) {
            return new SessionResponse(
                    session.getId(),
                    session.getStatus(),
                    session.getPathway(),
                    session.getCurrentTurnNumber(),
                    session.getStartedAt(),
                    session.getLastActivityAt(),
                    session.getCompletedAt(),
                    session.getCreatedAt());
        }
    }

    public record CompletionResponse(
            Long id,
            SessionStatus status,
            SessionPathway pathway,
            int currentTurnNumber,
            LocalDateTime startedAt,
            LocalDateTime lastActivityAt,
            LocalDateTime completedAt,
            LocalDateTime createdAt,
            boolean crisisDetected,
            boolean crisisScreeningPerformed,
            String crisisGuidance,
            List<CrisisResourceResponse> crisisResources) {
        private static CompletionResponse from(
                AssessmentSession session,
                boolean crisisDetected,
                boolean crisisScreeningPerformed,
                String crisisGuidance,
                List<CrisisResourceResponse> crisisResources) {
            return new CompletionResponse(
                    session.getId(),
                    session.getStatus(),
                    session.getPathway(),
                    session.getCurrentTurnNumber(),
                    session.getStartedAt(),
                    session.getLastActivityAt(),
                    session.getCompletedAt(),
                    session.getCreatedAt(),
                    crisisDetected,
                    crisisScreeningPerformed,
                    crisisGuidance,
                    crisisResources);
        }
    }
}
