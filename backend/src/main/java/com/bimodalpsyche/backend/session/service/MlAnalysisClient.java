package com.bimodalpsyche.backend.session.service;

import com.bimodalpsyche.backend.assessment.model.Severity;
import com.bimodalpsyche.backend.session.exception.MlAnalysisUnavailableException;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.HttpStatusCode;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestClient;
import tools.jackson.databind.PropertyNamingStrategies;
import tools.jackson.databind.annotation.JsonNaming;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.Map;

@Component
public class MlAnalysisClient {
    private final RestClient multimodalRestClient;

    public MlAnalysisClient(
            @Value("${app.ml.base-url:http://localhost:8000}") String baseUrl,
            @Value("${app.ml.multimodal-read-timeout:PT3M}") Duration multimodalReadTimeout) {
        JdkClientHttpRequestFactory multimodalRequestFactory = new JdkClientHttpRequestFactory(
                HttpClient.newBuilder()
                        .version(HttpClient.Version.HTTP_1_1)
                        .connectTimeout(Duration.ofSeconds(3))
                        .build());
        multimodalRequestFactory.setReadTimeout(multimodalReadTimeout);
        this.multimodalRestClient = RestClient.builder()
                .baseUrl(baseUrl)
                .requestFactory(multimodalRequestFactory)
                .build();
    }

    public MultimodalAnalysisResult analyzeMultimodal(byte[] audioWav, String filename) {
        return analyzeMultimodal(audioWav, filename, false);
    }

    public MultimodalAnalysisResult analyzeMultimodal(
            byte[] audioWav, String filename, boolean includeCrisisSignal) {
        ByteArrayResource audioResource = new ByteArrayResource(audioWav) {
            @Override
            public String getFilename() {
                return filename;
            }
        };
        HttpHeaders partHeaders = new HttpHeaders();
        partHeaders.setContentType(MediaType.parseMediaType("audio/wav"));
        MultiValueMap<String, Object> parts = new LinkedMultiValueMap<>();
        parts.add("file", new HttpEntity<>(audioResource, partHeaders));
        if (includeCrisisSignal) {
            parts.add("include_crisis_signal", "true");
        }

        MultimodalAnalysisResult result = multimodalRestClient.post()
                .uri("/fusion/multimodal")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(parts)
                .retrieve()
                .onStatus(HttpStatusCode::isError, (httpRequest, response) -> {
                    throw new MlServiceHttpException("/fusion/multimodal", response.getStatusCode().value());
                })
                .body(MultimodalAnalysisResult.class);
        return validateMultimodal(result, includeCrisisSignal);
    }

    public boolean detectCrisis(String text) {
        CrisisSignalResult result;
        try {
            result = multimodalRestClient.post()
                    .uri("/orchestrator/crisis")
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(Map.of("text", text))
                    .retrieve()
                    .body(CrisisSignalResult.class);
        } catch (RestClientException ex) {
            throw new MlAnalysisUnavailableException(
                    "Safety screening is unavailable. No session state was changed; use Crisis Support resources.",
                    ex);
        }
        if (result == null || result.isCrisis() == null) {
            throw new MlAnalysisUnavailableException(
                    "Safety screening returned an invalid response. No session state was changed.");
        }
        return result.isCrisis();
    }

    public static class MlServiceHttpException extends RuntimeException {
        private final String endpoint;
        private final int statusCode;

        public MlServiceHttpException(String endpoint, int statusCode) {
            super("ML endpoint " + endpoint + " returned HTTP " + statusCode);
            this.endpoint = endpoint;
            this.statusCode = statusCode;
        }

        public String endpoint() {
            return endpoint;
        }

        public int statusCode() {
            return statusCode;
        }
    }

    private MultimodalAnalysisResult validateMultimodal(
            MultimodalAnalysisResult result, boolean crisisSignalRequested) {
        if (result == null
                || result.score() == null || !Float.isFinite(result.score())
                || result.score() < 0f || result.score() > 24f
                || result.probability() == null || !Float.isFinite(result.probability())
                || result.probability() < 0f || result.probability() > 1f
                || result.rawScore() == null || !Float.isFinite(result.rawScore())
                || result.displayScore() == null || !Float.isFinite(result.displayScore())
                || result.displayScore() < 0f || result.displayScore() > 24f
                || result.severity() == null || result.explanation() == null
                || result.modelVariant() == null || result.modalityUsed() == null
                || result.qualityStatus() == null || result.unimodalBreakdown() == null
                || result.disclaimer() == null) {
            throw new IllegalStateException("ML service returned an invalid multimodal result");
        }
        if (crisisSignalRequested
                && (result.crisisDetected() == null || result.crisisScreeningPerformed() == null
                || result.crisisDetected() && !result.crisisScreeningPerformed())) {
            throw new IllegalStateException("ML service returned an invalid crisis-screening result");
        }
        try {
            Severity.valueOf(result.severity());
        } catch (IllegalArgumentException ex) {
            throw new IllegalStateException("ML service returned an invalid severity", ex);
        }
        return result;
    }

    @JsonNaming(PropertyNamingStrategies.SnakeCaseStrategy.class)
    public record MultimodalAnalysisResult(
            Float score,
            Float probability,
            String severity,
            String explanation,
            Float rawScore,
            Float displayScore,
            boolean binaryFlag,
            String modelVariant,
            String modalityUsed,
            String qualityStatus,
            Map<String, Object> unimodalBreakdown,
            String participantId,
            String responseId,
            String disclaimer,
            Boolean crisisDetected,
            Boolean crisisScreeningPerformed) {
        public Severity severityValue() {
            return Severity.valueOf(severity);
        }
    }

    @JsonNaming(PropertyNamingStrategies.SnakeCaseStrategy.class)
    public record CrisisSignalResult(Boolean isCrisis) {
    }

}
