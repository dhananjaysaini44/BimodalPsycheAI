package com.bimodalpsyche.backend.session.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;

import java.util.List;

public record Phq8AnswersRequest(
        @NotNull
        @Size(min = 8, max = 8, message = "Exactly eight PHQ-8 answers are required")
        List<@NotNull @Min(0) @Max(3) Integer> answers) {
}
