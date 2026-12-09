package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.session.dto.Phq8AnswersRequest;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import org.junit.jupiter.api.Test;
import org.mockito.InOrder;

import java.util.List;
import java.util.Optional;

import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class Phq8AnswerServiceTest {
    @Test
    void flushesAnswerDeletionBeforeInsertingReplacementRows() {
        AssessmentSession session = new AssessmentSession();
        session.setStatus(SessionStatus.IN_PROGRESS);
        session.setPathway(SessionPathway.PHQ8);
        AssessmentSessionRepository sessionRepository = mock(AssessmentSessionRepository.class);
        Phq8AnswerRepository answerRepository = mock(Phq8AnswerRepository.class);
        TextEncryptionService encryptionService = mock(TextEncryptionService.class);
        when(sessionRepository.findByIdAndUser_EmailForUpdate(42L, "owner@example.test"))
                .thenReturn(Optional.of(session));
        when(sessionRepository.findByIdAndUser_Email(42L, "owner@example.test"))
                .thenReturn(Optional.of(session));

        Phq8AnswerService service = new Phq8AnswerService(
                sessionRepository, answerRepository, encryptionService);
        service.saveAnswers(42L, "owner@example.test", new Phq8AnswersRequest(
                List.of(0, 1, 2, 3, 0, 1, 2, 3)));
        service.saveAnswers(42L, "owner@example.test", new Phq8AnswersRequest(
                List.of(3, 2, 1, 0, 3, 2, 1, 0)));

        InOrder order = inOrder(answerRepository);
        order.verify(answerRepository).deleteAllBySession_Id(42L);
        order.verify(answerRepository).flush();
        order.verify(answerRepository).saveAllAndFlush(org.mockito.ArgumentMatchers.anyList());
        order.verify(answerRepository).deleteAllBySession_Id(42L);
        order.verify(answerRepository).flush();
        order.verify(answerRepository).saveAllAndFlush(org.mockito.ArgumentMatchers.anyList());
    }
}
