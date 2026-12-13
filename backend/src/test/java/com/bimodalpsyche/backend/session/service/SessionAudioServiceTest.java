package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.mock.web.MockMultipartFile;

import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class SessionAudioServiceTest {
    private final AssessmentSessionRepository sessionRepository = mock(AssessmentSessionRepository.class);
    private final SessionAudioFileRepository audioFileRepository = mock(SessionAudioFileRepository.class);
    private final SessionQuestionService questionService = mock(SessionQuestionService.class);
    private final AudioStorageService storageService = mock(AudioStorageService.class);

    private SessionAudioService service;

    @BeforeEach
    void setUp() {
        service = new SessionAudioService(sessionRepository, audioFileRepository, questionService, storageService);
    }

    @Test
    void storesOneSessionRecordingAfterAllPromptsAreAnswered() {
        AssessmentSession session = activeVoiceSession();
        MockMultipartFile upload = new MockMultipartFile("file", "interview.wav", "audio/wav", new byte[]{1, 2, 3});
        when(sessionRepository.findByIdAndUser_EmailForUpdate(12L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(questionService.hasCompletedQuestionBank(session)).thenReturn(true);
        when(audioFileRepository.findBySession_Id(12L)).thenReturn(Optional.empty());
        when(storageService.storeSessionAudio(upload, 12L))
                .thenReturn(new AudioStorageService.StoredAudio(
                        "12/session-audio.enc", "interview.wav", "audio/wav", 3));
        when(audioFileRepository.saveAndFlush(any(SessionAudioFile.class)))
                .thenAnswer(invocation -> invocation.getArgument(0));

        SessionAudioService.SessionAudioResponse response =
                service.upload(12L, "owner@example.test", upload);

        assertEquals("interview.wav", response.filename());
        assertEquals(3L, response.sizeBytes());
        verify(storageService).storeSessionAudio(upload, 12L);
    }

    @Test
    void rejectsUploadBeforeEveryPromptHasBeenAnswered() {
        AssessmentSession session = activeVoiceSession();
        MockMultipartFile upload = new MockMultipartFile("file", "interview.wav", "audio/wav", new byte[]{1});
        when(sessionRepository.findByIdAndUser_EmailForUpdate(12L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(questionService.hasCompletedQuestionBank(session)).thenReturn(false);

        assertThrows(InvalidSessionStateException.class,
                () -> service.upload(12L, "owner@example.test", upload));

        verify(storageService, never()).storeSessionAudio(any(), any());
    }

    private static AssessmentSession activeVoiceSession() {
        AssessmentSession session = new AssessmentSession();
        session.setId(12L);
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        return session;
    }
}
