package com.bimodalpsyche.backend.auth.service;

import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import static org.springframework.test.web.client.match.MockRestRequestMatchers.content;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.header;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

class BrevoEmailClientTest {

    @Test
    void sendsTransactionalEmailUsingBrevoApi() {
        RestClient.Builder builder = RestClient.builder();
        MockRestServiceServer server = MockRestServiceServer.bindTo(builder).build();
        BrevoEmailClient client = new BrevoEmailClient(builder, "test-api-key", "verified@example.com");

        server.expect(requestTo("https://api.brevo.com/v3/smtp/email"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(header("api-key", "test-api-key"))
                .andExpect(content().json("""
                        {
                          "sender": {"email": "verified@example.com"},
                          "to": [{"email": "person@example.com"}],
                          "subject": "Verification",
                          "textContent": "Your code is 123456"
                        }
                        """))
                .andRespond(withSuccess());

        client.send("person@example.com", "Verification", "Your code is 123456");
        server.verify();
    }
}
