package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionSynchronization;
import org.springframework.transaction.support.TransactionSynchronizationManager;
import org.springframework.web.multipart.MultipartFile;

import java.time.LocalDateTime;

@Service
public class SessionAudioService {
    private final AssessmentSessionRepository sessionRepository;
    private final SessionAudioFileRepository sessionAudioFileRepository;
    private final SessionQuestionService sessionQuestionService;
    private final AudioStorageService audioStorageService;

    public SessionAudioService(
            AssessmentSessionRepository sessionRepository,
            SessionAudioFileRepository sessionAudioFileRepository,
            SessionQuestionService sessionQuestionService,
            AudioStorageService audioStorageService) {
        this.sessionRepository = sessionRepository;
        this.sessionAudioFileRepository = sessionAudioFileRepository;
        this.sessionQuestionService = sessionQuestionService;
        this.audioStorageService = audioStorageService;
    }

    @Transactional
    public SessionAudioResponse upload(Long sessionId, String email, MultipartFile upload) {
        AssessmentSession session = getOwnedSessionForUpdate(sessionId, email);
        requireVoiceSessionInProgress(session);
        if (!sessionQuestionService.hasCompletedQuestionBank(session)) {
            throw new InvalidSessionStateException(
                    "Answer every active question before uploading the complete interview audio.");
        }
        if (sessionAudioFileRepository.findBySession_Id(sessionId).isPresent()) {
            throw new InvalidSessionStateException("The interview audio has already been uploaded for this session.");
        }

        AudioStorageService.StoredAudio stored = null;
        try {
            stored = audioStorageService.storeSessionAudio(upload, sessionId);
            SessionAudioFile sessionAudioFile = new SessionAudioFile();
            sessionAudioFile.setSession(session);
            sessionAudioFile.setStoragePath(stored.storagePath());
            sessionAudioFile.setOriginalFilename(stored.originalFilename());
            sessionAudioFile.setMimeType(stored.mimeType());
            sessionAudioFile.setFileSize(stored.sizeBytes());
            sessionAudioFile.setEncryptionVersion("AES-256-GCM-v1");
            sessionAudioFile.setEncryptedAt(LocalDateTime.now());
            SessionAudioFile saved = sessionAudioFileRepository.saveAndFlush(sessionAudioFile);

            session.setLastActivityAt(LocalDateTime.now());
            sessionRepository.save(session);
            registerRollbackCleanup(stored.storagePath());
            return response(saved);
        } catch (RuntimeException exception) {
            if (stored != null) {
                audioStorageService.delete(stored.storagePath());
            }
            throw exception;
        }
    }

    @Transactional(readOnly = true)
    public SessionAudioResponse get(Long sessionId, String email) {
        getOwnedSession(sessionId, email);
        SessionAudioFile audioFile = sessionAudioFileRepository.findBySession_Id(sessionId)
                .orElseThrow(() -> new SessionNotFoundException("Session audio not found"));
        return response(audioFile);
    }

    private AssessmentSession getOwnedSessionForUpdate(Long sessionId, String email) {
        return sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
    }

    private void getOwnedSession(Long sessionId, String email) {
        sessionRepository.findByIdAndUser_Email(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
    }

    private static void requireVoiceSessionInProgress(AssessmentSession session) {
        if (session.getStatus() != SessionStatus.IN_PROGRESS) {
            throw new InvalidSessionStateException("Interview audio can only be uploaded to an in-progress session.");
        }
        if (session.getPathway() != SessionPathway.VOICE) {
            throw new InvalidSessionStateException("Interview audio is only accepted in the voice pathway.");
        }
    }

    private void registerRollbackCleanup(String storagePath) {
        if (TransactionSynchronizationManager.isSynchronizationActive()) {
            TransactionSynchronizationManager.registerSynchronization(new TransactionSynchronization() {
                @Override
                public void afterCompletion(int status) {
                    if (status != STATUS_COMMITTED) {
                        audioStorageService.delete(storagePath);
                    }
                }
            });
        }
    }

    private static SessionAudioResponse response(SessionAudioFile audioFile) {
        return new SessionAudioResponse(
                audioFile.getId(),
                audioFile.getOriginalFilename(),
                audioFile.getMimeType(),
                audioFile.getFileSize(),
                audioFile.getCreatedAt());
    }

    public record SessionAudioResponse(
            Long id,
            String filename,
            String mimeType,
            Long sizeBytes,
            LocalDateTime uploadedAt) {
    }
}
