package com.bimodalpsyche.backend.crisis.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

public record SubmitSafetyTextRequest(
        @NotBlank @Size(max = 4000) String text) {
}
