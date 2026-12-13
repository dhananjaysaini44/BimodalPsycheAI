package com.bimodalpsyche.backend.session.controller;

import com.bimodalpsyche.backend.session.dto.Phq8AnswersRequest;
import com.bimodalpsyche.backend.session.service.Phq8AnswerService;
import com.bimodalpsyche.backend.session.service.Phq8AnswerService.QuestionnaireResponse;
import jakarta.validation.Valid;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/session/{sessionId}/phq8")
public class Phq8AnswerController {
    private final Phq8AnswerService phq8AnswerService;

    public Phq8AnswerController(Phq8AnswerService phq8AnswerService) {
        this.phq8AnswerService = phq8AnswerService;
    }

    @GetMapping("/answers")
    public QuestionnaireResponse getAnswers(
            @PathVariable Long sessionId,
            @AuthenticationPrincipal UserDetails user) {
        return phq8AnswerService.getAnswers(sessionId, user.getUsername());
    }

    @PutMapping("/answers")
    public QuestionnaireResponse saveAnswers(
            @PathVariable Long sessionId,
            @AuthenticationPrincipal UserDetails user,
            @Valid @RequestBody Phq8AnswersRequest request) {
        return phq8AnswerService.saveAnswers(sessionId, user.getUsername(), request);
    }
}
