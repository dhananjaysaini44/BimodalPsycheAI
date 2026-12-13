package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.crisis.repository.CrisisResourceRepository;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.ResponseType;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.model.SessionTurn;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.SessionTurnRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;

@Service
public class SessionTurnService {
    private final AssessmentSessionRepository sessionRepository;
    private final SessionTurnRepository sessionTurnRepository;
    private final TextEncryptionService textEncryptionService;
    private final CrisisResourceRepository crisisResourceRepository;

    public SessionTurnService(
            AssessmentSessionRepository sessionRepository,
            SessionTurnRepository sessionTurnRepository,
            TextEncryptionService textEncryptionService,
            CrisisResourceRepository crisisResourceRepository) {
        this.sessionRepository = sessionRepository;
        this.sessionTurnRepository = sessionTurnRepository;
        this.textEncryptionService = textEncryptionService;
        this.crisisResourceRepository = crisisResourceRepository;
    }

    @Transactional
    public TurnResponse submitTextTurn(Long sessionId, String email, Long questionVariantId, String responseText) {
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        if (session.getStatus() != SessionStatus.IN_PROGRESS) {
            throw new InvalidSessionStateException("A response can only be added to an in-progress session.");
        }
        throw new InvalidSessionStateException(
                "Text turns are not supported. Use voice audio or submit PHQ-8 answer scores.");
    }

    @Transactional(readOnly = true)
    public java.util.List<TurnHistoryResponse> getTurns(Long sessionId, String email) {
        sessionRepository.findByIdAndUser_Email(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        return sessionTurnRepository.findAllBySession_IdOrderByTurnNumberAsc(sessionId)
                .stream()
                .map(turn -> new TurnHistoryResponse(
                        turn.getId(),
                        turn.getTurnNumber(),
                        turn.getQuestionTextSnapshot(),
                        turn.getResponseType(),
                        turn.getResponseTextEncrypted() == null ? null
                                : textEncryptionService.decrypt(turn.getResponseTextEncrypted()),
                        turn.getSentimentScore(),
                        turn.isCrisisDetected(),
                        crisisGuidance(turn.isCrisisDetected()),
                        crisisResources(turn.isCrisisDetected()),
                        turn.getCreatedAt()))
                .toList();
    }

    private String crisisGuidance(boolean crisisDetected) {
        if (!crisisDetected) {
            return null;
        }
        return "Some words in your response triggered an automated support signal. This is not a diagnosis or an emergency assessment. The conversation is paused. If you may be in immediate danger, contact your local emergency service or a trusted person now; consider reaching out to a qualified mental-health professional.";
    }

    private java.util.List<CrisisResourceResponse> crisisResources(boolean crisisDetected) {
        if (!crisisDetected) {
            return java.util.List.of();
        }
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

    public record TurnResponse(
            Long id,
            int turnNumber,
            String questionText,
            float sentimentScore,
            boolean crisisDetected,
            String crisisGuidance,
            java.util.List<CrisisResourceResponse> crisisResources,
            LocalDateTime createdAt) {
    }

    public record TurnHistoryResponse(
            Long id,
            int turnNumber,
            String questionText,
            ResponseType responseType,
            String responseText,
            Float sentimentScore,
            boolean crisisDetected,
            String crisisGuidance,
            java.util.List<CrisisResourceResponse> crisisResources,
            LocalDateTime createdAt) {
    }

    public record CrisisResourceResponse(
            String name,
            String description,
            String phone,
            String url,
            String country,
            String resourceType) {
    }
}
