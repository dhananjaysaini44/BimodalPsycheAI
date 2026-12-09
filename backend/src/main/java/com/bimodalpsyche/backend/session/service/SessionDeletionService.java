package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.assessment.model.Assessment;
import com.bimodalpsyche.backend.assessment.repository.AssessmentAnalysisResultRepository;
import com.bimodalpsyche.backend.assessment.repository.AssessmentRepository;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.model.SessionTurn;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.session.repository.SessionTurnRepository;
import com.bimodalpsyche.backend.session.repository.TurnAnalysisRepository;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionSynchronization;
import org.springframework.transaction.support.TransactionSynchronizationManager;

import java.util.List;

@Service
@Slf4j
public class SessionDeletionService {
    private final AssessmentSessionRepository sessionRepository;
    private final SessionTurnRepository turnRepository;
    private final SessionAudioFileRepository sessionAudioFileRepository;
    private final TurnAnalysisRepository turnAnalysisRepository;
    private final CrisisEventRepository crisisEventRepository;
    private final Phq8AnswerRepository phq8AnswerRepository;
    private final AssessmentRepository assessmentRepository;
    private final AssessmentAnalysisResultRepository analysisResultRepository;
    private final AudioStorageService audioStorageService;

    public SessionDeletionService(
            AssessmentSessionRepository sessionRepository,
            SessionTurnRepository turnRepository,
            SessionAudioFileRepository sessionAudioFileRepository,
            TurnAnalysisRepository turnAnalysisRepository,
            CrisisEventRepository crisisEventRepository,
            Phq8AnswerRepository phq8AnswerRepository,
            AssessmentRepository assessmentRepository,
            AssessmentAnalysisResultRepository analysisResultRepository,
            AudioStorageService audioStorageService) {
        this.sessionRepository = sessionRepository;
        this.turnRepository = turnRepository;
        this.sessionAudioFileRepository = sessionAudioFileRepository;
        this.turnAnalysisRepository = turnAnalysisRepository;
        this.crisisEventRepository = crisisEventRepository;
        this.phq8AnswerRepository = phq8AnswerRepository;
        this.assessmentRepository = assessmentRepository;
        this.analysisResultRepository = analysisResultRepository;
        this.audioStorageService = audioStorageService;
    }

    @Transactional
    public void delete(Long sessionId, String email) {
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));

        List<SessionTurn> turns = turnRepository.findAllBySession_IdOrderByTurnNumberAsc(sessionId);
        List<Assessment> assessments = assessmentRepository.findAllBySession_IdIn(List.of(sessionId));
        List<Long> turnIds = turns.stream().map(SessionTurn::getId).toList();
        List<Long> assessmentIds = assessments.stream().map(Assessment::getId).toList();

        crisisEventRepository.deleteAllBySession_Id(sessionId);
        phq8AnswerRepository.deleteAllBySession_Id(sessionId);
        if (!assessmentIds.isEmpty()) {
            analysisResultRepository.deleteAllByAssessment_IdIn(assessmentIds);
            assessmentRepository.deleteAll(assessments);
        }
        sessionAudioFileRepository.findBySession_Id(sessionId).ifPresent(sessionAudioFileRepository::delete);
        if (!turnIds.isEmpty()) {
            turnAnalysisRepository.deleteAllByTurn_IdIn(turnIds);
            turnRepository.deleteAll(turns);
        }
        sessionRepository.delete(session);

        if (TransactionSynchronizationManager.isSynchronizationActive()) {
            TransactionSynchronizationManager.registerSynchronization(new TransactionSynchronization() {
                @Override
                public void afterCommit() {
                    deleteStoredAudio(sessionId);
                }
            });
        } else {
            deleteStoredAudio(sessionId);
        }
    }

    private void deleteStoredAudio(Long sessionId) {
        try {
            audioStorageService.deleteSessionAudio(sessionId);
        } catch (RuntimeException exception) {
            log.error("Could not remove stored audio after deleting session {}", sessionId, exception);
        }
    }
}
