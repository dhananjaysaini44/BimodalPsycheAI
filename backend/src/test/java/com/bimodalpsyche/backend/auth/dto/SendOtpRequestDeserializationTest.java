package com.bimodalpsyche.backend.auth.dto;

import com.bimodalpsyche.backend.auth.model.AccountSecurityAction;
import com.bimodalpsyche.backend.user.dto.SendAccountSecurityOtpRequest;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SendOtpRequestDeserializationTest {

    @Test
    void deserializesAndNormalizesEmail() throws Exception {
        SendOtpRequest request = new ObjectMapper().readValue(
                "{\"email\":\"  PERSON@EXAMPLE.COM  \"}",
                SendOtpRequest.class
        );

        assertEquals("person@example.com", request.getEmail());
    }

    @Test
    void deserializesAccountSecurityAction() throws Exception {
        SendAccountSecurityOtpRequest request = new ObjectMapper().readValue(
                "{\"action\":\"ACCOUNT_DELETION\"}",
                SendAccountSecurityOtpRequest.class
        );

        assertEquals(AccountSecurityAction.ACCOUNT_DELETION, request.getAction());
    }
}
