package com.bimodalpsyche.backend.session.dto;

import com.bimodalpsyche.backend.session.model.SessionPathway;
import jakarta.validation.constraints.AssertTrue;
import jakarta.validation.constraints.NotNull;

public record StartSessionRequest(@NotNull SessionPathway pathway) {
    @AssertTrue(message = "Select either the VOICE or PHQ8 pathway")
    public boolean isSupportedPathway() {
        return pathway == SessionPathway.VOICE || pathway == SessionPathway.PHQ8;
    }
}
