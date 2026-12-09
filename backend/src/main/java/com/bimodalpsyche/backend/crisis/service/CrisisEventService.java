package com.bimodalpsyche.backend.crisis.service;

import com.bimodalpsyche.backend.crisis.model.CrisisEvent;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;

@Service
public class CrisisEventService {
    public static final String SAFETY_TEXT_DETECTION_TYPE = "SAFETY_TEXT";
    public static final String VOICE_TRANSCRIPT_DETECTION_TYPE = "VOICE_TRANSCRIPT";

    private final AssessmentSessionRepository sessionRepository;
    private final CrisisEventRepository crisisEventRepository;

    public CrisisEventService(
            AssessmentSessionRepository sessionRepository,
            CrisisEventRepository crisisEventRepository) {
        this.sessionRepository = sessionRepository;
        this.crisisEventRepository = crisisEventRepository;
    }

    @Transactional
    public SessionStatus pauseForSafetyText(Long sessionId, String email, boolean resourcesAvailable) {
        return pauseForCrisis(sessionId, email, SAFETY_TEXT_DETECTION_TYPE, resourcesAvailable);
    }

    @Transactional
    public SessionStatus pauseForVoiceTranscript(Long sessionId, String email, boolean resourcesAvailable) {
        return pauseForCrisis(sessionId, email, VOICE_TRANSCRIPT_DETECTION_TYPE, resourcesAvailable);
    }

    @Transactional
    public SessionStatus pauseForCrisis(
            Long sessionId, String email, String detectionType, boolean resourcesAvailable) {
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        if (session.getStatus() != SessionStatus.IN_PROGRESS && session.getStatus() != SessionStatus.PAUSED) {
            throw new InvalidSessionStateException("Safety checks are only available for unfinished sessions.");
        }

        LocalDateTime now = LocalDateTime.now();
        session.setStatus(SessionStatus.PAUSED);
        session.setLastActivityAt(now);
        sessionRepository.saveAndFlush(session);

        CrisisEvent event = new CrisisEvent();
        event.setSession(session);
        event.setDetectedAt(now);
        event.setDetectionType(detectionType);
        event.setResourceShown(resourcesAvailable);
        crisisEventRepository.save(event);
        return session.getStatus();
    }
}
