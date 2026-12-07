package com.bimodalpsyche.backend.session.controller;

import com.bimodalpsyche.backend.session.service.SessionAudioService;
import com.bimodalpsyche.backend.session.service.SessionAudioService.SessionAudioResponse;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

@RestController
public class SessionAudioController {
    private final SessionAudioService sessionAudioService;

    public SessionAudioController(SessionAudioService sessionAudioService) {
        this.sessionAudioService = sessionAudioService;
    }

    @PostMapping(value = "/session/{sessionId}/audio", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<SessionAudioResponse> upload(
            @PathVariable Long sessionId,
            @AuthenticationPrincipal UserDetails user,
            @RequestParam("file") MultipartFile file) {
        return ResponseEntity.status(HttpStatus.CREATED)
                .body(sessionAudioService.upload(sessionId, user.getUsername(), file));
    }

    @GetMapping("/session/{sessionId}/audio")
    public SessionAudioResponse get(
            @PathVariable Long sessionId,
            @AuthenticationPrincipal UserDetails user) {
        return sessionAudioService.get(sessionId, user.getUsername());
    }
}
