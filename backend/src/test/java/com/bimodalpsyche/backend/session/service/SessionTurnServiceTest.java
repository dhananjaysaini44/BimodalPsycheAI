package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.crisis.repository.CrisisResourceRepository;
import com.bimodalpsyche.backend.session.repository.SessionTurnRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class SessionTurnServiceTest {
    private static final String EMAIL = "person@example.com";
    private static final Long SESSION_ID = 25L;
    private static final Long QUESTION_ID = 7L;

    @Mock
    private AssessmentSessionRepository sessionRepository;
    @Mock
    private SessionTurnRepository sessionTurnRepository;
    @Mock
    private TextEncryptionService textEncryptionService;
    @Mock
    private CrisisResourceRepository crisisResourceRepository;

    private SessionTurnService service;

    @BeforeEach
    void setUp() {
        service = new SessionTurnService(
                sessionRepository,
                sessionTurnRepository,
                textEncryptionService,
                crisisResourceRepository);
    }

    @Test
    void rejectsTextTurnForSessionNotOwnedByUser() {
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL)).thenReturn(Optional.empty());

        assertThrows(SessionNotFoundException.class, () -> service.submitTextTurn(
                SESSION_ID, EMAIL, QUESTION_ID, "answer"));

        verify(sessionTurnRepository, never()).saveAndFlush(any());
    }

    @Test
    void refusesResponsesForCompletedSession() {
        AssessmentSession session = activeSession();
        session.setStatus(SessionStatus.COMPLETED);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL)).thenReturn(Optional.of(session));

        assertThrows(InvalidSessionStateException.class, () -> service.submitTextTurn(
                SESSION_ID, EMAIL, QUESTION_ID, "answer"));

        verify(sessionTurnRepository, never()).saveAndFlush(any());
    }

    @Test
    void refusesTextTurnsInVoicePathway() {
        AssessmentSession session = activeSession();
        session.setPathway(SessionPathway.VOICE);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL))
                .thenReturn(Optional.of(session));

        assertThrows(InvalidSessionStateException.class, () -> service.submitTextTurn(
                SESSION_ID, EMAIL, QUESTION_ID, "answer"));

        verify(sessionTurnRepository, never()).saveAndFlush(any());
    }

    @Test
    void refusesTextTurnsInPhq8Pathway() {
        AssessmentSession session = activeSession();
        session.setPathway(SessionPathway.PHQ8);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL))
                .thenReturn(Optional.of(session));

        assertThrows(InvalidSessionStateException.class, () -> service.submitTextTurn(
                SESSION_ID, EMAIL, QUESTION_ID, "answer"));

        verify(sessionTurnRepository, never()).saveAndFlush(any());
    }

    private AssessmentSession activeSession() {
        AssessmentSession session = new AssessmentSession();
        session.setId(SESSION_ID);
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        session.setCurrentTurnNumber(0);
        return session;
    }
}
