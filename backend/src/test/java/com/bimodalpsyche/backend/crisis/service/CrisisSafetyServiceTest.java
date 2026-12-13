package com.bimodalpsyche.backend.crisis.service;

import com.bimodalpsyche.backend.crisis.dto.CrisisResourceResponse;
import com.bimodalpsyche.backend.crisis.model.CrisisResource;
import com.bimodalpsyche.backend.crisis.repository.CrisisResourceRepository;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.service.MlAnalysisClient;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class CrisisSafetyServiceTest {
    private static final Long SESSION_ID = 25L;
    private static final String EMAIL = "person@example.com";
    private static final String SAFETY_TEXT = "I need help.";

    @Mock
    private AssessmentSessionRepository sessionRepository;
    @Mock
    private CrisisResourceRepository crisisResourceRepository;
    @Mock
    private MlAnalysisClient mlAnalysisClient;
    @Mock
    private CrisisEventService crisisEventService;

    private CrisisSafetyService service;

    @BeforeEach
    void setUp() {
        service = new CrisisSafetyService(
                sessionRepository, crisisResourceRepository, mlAnalysisClient, crisisEventService);
    }

    @Test
    void positiveSafetySignalPausesSessionAndReturnsResources() {
        AssessmentSession session = activeSession();
        when(sessionRepository.findByIdAndUser_Email(SESSION_ID, EMAIL)).thenReturn(Optional.of(session));
        when(mlAnalysisClient.detectCrisis(SAFETY_TEXT)).thenReturn(true);
        when(crisisResourceRepository.findAllByActiveTrueOrderByPriorityAsc())
                .thenReturn(List.of(resource()));
        when(crisisEventService.pauseForSafetyText(SESSION_ID, EMAIL, true))
                .thenReturn(SessionStatus.PAUSED);

        CrisisSafetyService.SafetyCheckResponse response =
                service.checkSafetyText(SESSION_ID, EMAIL, SAFETY_TEXT);

        assertTrue(response.crisisDetected());
        assertEquals(SessionStatus.PAUSED, response.sessionStatus());
        assertEquals(1, response.resources().size());
        assertTrue(response.guidance().contains("not a diagnosis"));
        verify(crisisEventService).pauseForSafetyText(SESSION_ID, EMAIL, true);
    }

    @Test
    void negativeSafetySignalDoesNotPauseOrCreateAnEvent() {
        AssessmentSession session = activeSession();
        when(sessionRepository.findByIdAndUser_Email(SESSION_ID, EMAIL))
                .thenReturn(Optional.of(session), Optional.of(session));
        when(mlAnalysisClient.detectCrisis(SAFETY_TEXT)).thenReturn(false);

        CrisisSafetyService.SafetyCheckResponse response =
                service.checkSafetyText(SESSION_ID, EMAIL, SAFETY_TEXT);

        assertFalse(response.crisisDetected());
        assertEquals(SessionStatus.IN_PROGRESS, response.sessionStatus());
        assertTrue(response.resources().isEmpty());
        verify(crisisEventService, never()).pauseForSafetyText(SESSION_ID, EMAIL, true);
        verify(crisisResourceRepository, never()).findAllByActiveTrueOrderByPriorityAsc();
    }

    @Test
    void doesNotSendTextToMlForUnownedSessions() {
        when(sessionRepository.findByIdAndUser_Email(SESSION_ID, EMAIL)).thenReturn(Optional.empty());

        assertThrows(SessionNotFoundException.class,
                () -> service.checkSafetyText(SESSION_ID, EMAIL, SAFETY_TEXT));

        verify(mlAnalysisClient, never()).detectCrisis(SAFETY_TEXT);
    }

    private AssessmentSession activeSession() {
        AssessmentSession session = new AssessmentSession();
        session.setId(SESSION_ID);
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.VOICE);
        return session;
    }

    private CrisisResource resource() {
        CrisisResource resource = new CrisisResource();
        resource.setName("Helpline");
        resource.setDescription("Support service");
        resource.setPhone("123");
        resource.setUrl("https://example.test");
        resource.setCountry("Test");
        resource.setResourceType("HELPLINE");
        return resource;
    }
}
