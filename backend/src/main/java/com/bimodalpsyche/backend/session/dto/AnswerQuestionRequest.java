package com.bimodalpsyche.backend.session.dto;

import jakarta.validation.constraints.NotNull;

public record AnswerQuestionRequest(@NotNull Long questionVariantId) {
}
