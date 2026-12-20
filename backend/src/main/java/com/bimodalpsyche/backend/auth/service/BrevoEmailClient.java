package com.bimodalpsyche.backend.auth.service;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;

import java.util.List;
import java.util.Map;

@Service
public class BrevoEmailClient {

    private final RestClient restClient;
    private final String senderEmail;

    @Autowired
    public BrevoEmailClient(
            @Value("${app.brevo.api-key}") String apiKey,
            @Value("${app.mail.from}") String senderEmail
    ) {
        this(RestClient.builder(), apiKey, senderEmail);
    }

    BrevoEmailClient(RestClient.Builder restClientBuilder, String apiKey, String senderEmail) {
        this.restClient = restClientBuilder
                .baseUrl("https://api.brevo.com/v3")
                .defaultHeader("api-key", apiKey)
                .build();
        this.senderEmail = senderEmail;
    }

    public void send(String recipient, String subject, String textContent) {
        Map<String, Object> request = Map.of(
                "sender", Map.of("email", senderEmail),
                "to", List.of(Map.of("email", recipient)),
                "subject", subject,
                "textContent", textContent
        );

        restClient.post()
                .uri("/smtp/email")
                .body(request)
                .retrieve()
                .toBodilessEntity();
    }
}
