package com.bimodalpsyche.backend.crisis.service;

import com.bimodalpsyche.backend.crisis.dto.CrisisResourceResponse;
import com.bimodalpsyche.backend.crisis.repository.CrisisResourceRepository;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.service.MlAnalysisClient;
import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class CrisisSafetyService {
    public static final String CRISIS_GUIDANCE =
            "Your text matched an automated support signal. This is not a diagnosis or an emergency assessment. "
                    + "If you may be in immediate danger, contact local emergency services or a trusted person now.";

    private final AssessmentSessionRepository sessionRepository;
    private final CrisisResourceRepository crisisResourceRepository;
    private final MlAnalysisClient mlAnalysisClient;
    private final CrisisEventService crisisEventService;

    public CrisisSafetyService(
            AssessmentSessionRepository sessionRepository,
            CrisisResourceRepository crisisResourceRepository,
            MlAnalysisClient mlAnalysisClient,
            CrisisEventService crisisEventService) {
        this.sessionRepository = sessionRepository;
        this.crisisResourceRepository = crisisResourceRepository;
        this.mlAnalysisClient = mlAnalysisClient;
        this.crisisEventService = crisisEventService;
    }

    public SafetyCheckResponse checkSafetyText(Long sessionId, String email, String text) {
        AssessmentSession session = getOwnedSession(sessionId, email);
        requireUnfinishedSession(session);

        boolean crisisDetected = mlAnalysisClient.detectCrisis(text);
        if (!crisisDetected) {
            return new SafetyCheckResponse(false, getOwnedSession(sessionId, email).getStatus(), null, List.of());
        }

        List<CrisisResourceResponse> resources = getActiveResources();
        SessionStatus status = crisisEventService.pauseForSafetyText(
                sessionId, email, !resources.isEmpty());
        return new SafetyCheckResponse(true, status, CRISIS_GUIDANCE, resources);
    }

    public List<CrisisResourceResponse> getActiveResources() {
        return crisisResourceRepository.findAllByActiveTrueOrderByPriorityAsc().stream()
                .map(resource -> new CrisisResourceResponse(
                        resource.getName(),
                        resource.getDescription(),
                        resource.getPhone(),
                        resource.getUrl(),
                        resource.getCountry(),
                        resource.getResourceType()))
                .toList();
    }

    private AssessmentSession getOwnedSession(Long sessionId, String email) {
        return sessionRepository.findByIdAndUser_Email(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
    }

    private static void requireUnfinishedSession(AssessmentSession session) {
        if (session.getStatus() != SessionStatus.IN_PROGRESS && session.getStatus() != SessionStatus.PAUSED) {
            throw new InvalidSessionStateException("Safety checks are only available for unfinished sessions.");
        }
    }

    public record SafetyCheckResponse(
            boolean crisisDetected,
            SessionStatus sessionStatus,
            String guidance,
            List<CrisisResourceResponse> resources) {
    }
}
