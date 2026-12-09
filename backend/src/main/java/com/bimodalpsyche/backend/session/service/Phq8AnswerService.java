package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.session.dto.Phq8AnswersRequest;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.Phq8Answer;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionStatus;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.service.TextEncryptionService;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

@Service
public class Phq8AnswerService {
    private static final List<Integer> ALLOWED_SCORES = List.of(0, 1, 2, 3);

    private final AssessmentSessionRepository sessionRepository;
    private final Phq8AnswerRepository answerRepository;
    private final TextEncryptionService encryptionService;

    public Phq8AnswerService(
            AssessmentSessionRepository sessionRepository,
            Phq8AnswerRepository answerRepository,
            TextEncryptionService encryptionService) {
        this.sessionRepository = sessionRepository;
        this.answerRepository = answerRepository;
        this.encryptionService = encryptionService;
    }

    @Transactional(readOnly = true)
    public QuestionnaireResponse getAnswers(Long sessionId, String email) {
        AssessmentSession session = sessionRepository.findByIdAndUser_Email(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        requirePhq8Pathway(session);

        Map<Integer, Integer> savedAnswers = answerRepository
                .findAllBySession_IdOrderByItemNumberAsc(sessionId).stream()
                .collect(Collectors.toMap(
                        Phq8Answer::getItemNumber,
                        answer -> Integer.parseInt(encryptionService.decrypt(answer.getAnswerScoreEncrypted()))));
        List<QuestionSlot> items = IntStream.rangeClosed(1, 8)
                .mapToObj(itemNumber -> new QuestionSlot(itemNumber, savedAnswers.get(itemNumber)))
                .toList();
        return new QuestionnaireResponse(sessionId, items, ALLOWED_SCORES);
    }

    @Transactional
    public QuestionnaireResponse saveAnswers(Long sessionId, String email, Phq8AnswersRequest request) {
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        requirePhq8Pathway(session);
        if (session.getStatus() != SessionStatus.IN_PROGRESS) {
            throw new InvalidSessionStateException("PHQ-8 answers can only be saved in an in-progress session.");
        }

        answerRepository.deleteAllBySession_Id(sessionId);
        answerRepository.flush();
        List<Phq8Answer> answers = IntStream.range(0, request.answers().size())
                .mapToObj(index -> {
                    Phq8Answer answer = new Phq8Answer();
                    answer.setSession(session);
                    answer.setItemNumber(index + 1);
                    answer.setAnswerScoreEncrypted(
                            encryptionService.encrypt(request.answers().get(index).toString()));
                    return answer;
                })
                .toList();
        answerRepository.saveAllAndFlush(answers);
        return getAnswers(sessionId, email);
    }

    private void requirePhq8Pathway(AssessmentSession session) {
        if (session.getPathway() != SessionPathway.PHQ8) {
            throw new InvalidSessionStateException("This session is not using the PHQ-8 pathway.");
        }
    }

    public record QuestionnaireResponse(
            Long sessionId,
            List<QuestionSlot> items,
            List<Integer> allowedScores) {
    }

    public record QuestionSlot(int itemNumber, Integer answerScore) {
    }
}
