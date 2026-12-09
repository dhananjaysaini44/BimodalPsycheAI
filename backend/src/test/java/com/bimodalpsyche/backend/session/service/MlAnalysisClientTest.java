package com.bimodalpsyche.backend.session.service;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MlAnalysisClientTest {
    @Test
    void sendsWavToTheMultimodalEndpoint() throws IOException {
        List<String> requestHeaders = new ArrayList<>();
        List<String> requestBodies = new ArrayList<>();
        List<String> contentTypes = new ArrayList<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/fusion/multimodal", exchange -> {
            requestHeaders.add(exchange.getRequestHeaders().toString());
            requestBodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            contentTypes.add(exchange.getRequestHeaders().getFirst("Content-Type"));
            respond(exchange, """
                    {
                      "score":8.0,
                      "probability":0.3,
                      "severity":"LOW",
                      "explanation":"screening result",
                      "raw_score":8.0,
                      "display_score":8.0,
                      "binary_flag":false,
                      "model_variant":"early_model",
                      "modality_used":"multimodal",
                      "quality_status":"ok",
                      "unimodal_breakdown":{},
                      "participant_id":null,
                      "response_id":null,
                      "disclaimer":"non-diagnostic"
                    }
                    """);
        });
        server.start();
        try {
            MlAnalysisClient client = new MlAnalysisClient(
                    "http://127.0.0.1:" + server.getAddress().getPort(), java.time.Duration.ofSeconds(5));

            MlAnalysisClient.MultimodalAnalysisResult result =
                    client.analyzeMultimodal(new byte[]{1, 2, 3}, "session.wav");

            assertEquals(8f, result.score());
            assertEquals(1, requestBodies.size());
            assertTrue(requestBodies.getFirst().contains("session.wav"));
            assertTrue(contentTypes.getFirst().startsWith("multipart/form-data"));
            assertTrue(requestHeaders.stream().noneMatch(headers -> headers.contains("Upgrade=[h2c]")));
        } finally {
            server.stop(0);
        }
    }

    @Test
    void requestsCrisisSignalWithoutReturningTranscript() throws IOException {
        List<String> requestBodies = new ArrayList<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/fusion/multimodal", exchange -> {
            requestBodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            respond(exchange, """
                    {
                      "score":8.0,
                      "probability":0.3,
                      "severity":"LOW",
                      "explanation":"screening result",
                      "raw_score":8.0,
                      "display_score":8.0,
                      "binary_flag":false,
                      "model_variant":"early_model",
                      "modality_used":"multimodal",
                      "quality_status":"ok",
                      "unimodal_breakdown":{},
                      "participant_id":null,
                      "response_id":null,
                      "disclaimer":"non-diagnostic",
                      "crisis_detected":true,
                      "crisis_screening_performed":true
                    }
                    """);
        });
        server.start();
        try {
            MlAnalysisClient client = new MlAnalysisClient(
                    "http://127.0.0.1:" + server.getAddress().getPort(), java.time.Duration.ofSeconds(5));

            MlAnalysisClient.MultimodalAnalysisResult result =
                    client.analyzeMultimodal(new byte[]{1, 2, 3}, "session.wav", true);

            assertEquals(true, result.crisisDetected());
            assertEquals(true, result.crisisScreeningPerformed());
            assertTrue(requestBodies.getFirst().contains("include_crisis_signal"));
            assertTrue(requestBodies.getFirst().contains("true"));
            assertTrue(!requestBodies.getFirst().contains("transcript"));
        } finally {
            server.stop(0);
        }
    }

    @Test
    void sendsSafetyTextToTheCrisisEndpointAndParsesItsSignal() throws IOException {
        List<String> requestBodies = new ArrayList<>();
        List<String> contentTypes = new ArrayList<>();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/orchestrator/crisis", exchange -> {
            requestBodies.add(new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            contentTypes.add(exchange.getRequestHeaders().getFirst("Content-Type"));
            respond(exchange, "{\"is_crisis\":true}");
        });
        server.start();
        try {
            MlAnalysisClient client = new MlAnalysisClient(
                    "http://127.0.0.1:" + server.getAddress().getPort(), java.time.Duration.ofSeconds(5));

            assertTrue(client.detectCrisis("I need immediate help."));

            assertEquals(1, requestBodies.size());
            assertTrue(requestBodies.getFirst().contains("\"text\":\"I need immediate help.\""));
            assertTrue(contentTypes.getFirst().startsWith("application/json"));
        } finally {
            server.stop(0);
        }
    }

    private static void respond(com.sun.net.httpserver.HttpExchange exchange, String body) throws IOException {
        byte[] response = body.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.sendResponseHeaders(200, response.length);
        try (var output = exchange.getResponseBody()) {
            output.write(response);
        }
    }
}
