package com.bimodalpsyche.backend.crisis.service;

import com.bimodalpsyche.backend.crisis.model.CrisisEvent;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class CrisisEventServiceTest {
    private static final Long SESSION_ID = 25L;
    private static final String EMAIL = "person@example.com";

    @Mock
    private AssessmentSessionRepository sessionRepository;
    @Mock
    private CrisisEventRepository crisisEventRepository;

    private CrisisEventService service;

    @BeforeEach
    void setUp() {
        service = new CrisisEventService(sessionRepository, crisisEventRepository);
    }

    @Test
    void pausesOwnedSessionAndStoresOnlyCrisisEventMetadata() {
        AssessmentSession session = new AssessmentSession();
        session.setId(SESSION_ID);
        session.setPathway(SessionPathway.PHQ8);
        session.setStatus(SessionStatus.IN_PROGRESS);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL))
                .thenReturn(Optional.of(session));

        SessionStatus status = service.pauseForSafetyText(SESSION_ID, EMAIL, true);

        assertEquals(SessionStatus.PAUSED, status);
        verify(sessionRepository).saveAndFlush(session);
        ArgumentCaptor<CrisisEvent> eventCaptor = ArgumentCaptor.forClass(CrisisEvent.class);
        verify(crisisEventRepository).save(eventCaptor.capture());
        CrisisEvent event = eventCaptor.getValue();
        assertEquals(session, event.getSession());
        assertEquals("SAFETY_TEXT", event.getDetectionType());
        assertEquals(null, event.getTurn());
        assertEquals(true, event.isResourceShown());
    }

    @Test
    void doesNotRecordEventForCompletedSession() {
        AssessmentSession session = new AssessmentSession();
        session.setStatus(SessionStatus.COMPLETED);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(SESSION_ID, EMAIL))
                .thenReturn(Optional.of(session));

        assertThrows(InvalidSessionStateException.class,
                () -> service.pauseForSafetyText(SESSION_ID, EMAIL, true));

        verify(sessionRepository, never()).saveAndFlush(any());
        verify(crisisEventRepository, never()).save(any());
    }
}
