package com.bimodalpsyche.backend.crisis.dto;

public record CrisisResourceResponse(
        String name,
        String description,
        String phone,
        String url,
        String country,
        String resourceType) {
}
