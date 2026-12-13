package com.bimodalpsyche.backend.crisis.controller;

import com.bimodalpsyche.backend.crisis.dto.SubmitSafetyTextRequest;
import com.bimodalpsyche.backend.crisis.service.CrisisSafetyService;
import com.bimodalpsyche.backend.crisis.service.CrisisSafetyService.SafetyCheckResponse;
import jakarta.validation.Valid;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/session/{sessionId}/crisis")
public class SessionCrisisController {
    private final CrisisSafetyService crisisSafetyService;

    public SessionCrisisController(CrisisSafetyService crisisSafetyService) {
        this.crisisSafetyService = crisisSafetyService;
    }

    @PostMapping
    public SafetyCheckResponse submitSafetyText(
            @PathVariable Long sessionId,
            @AuthenticationPrincipal UserDetails user,
            @Valid @RequestBody SubmitSafetyTextRequest request) {
        return crisisSafetyService.checkSafetyText(sessionId, user.getUsername(), request.text());
    }
}
