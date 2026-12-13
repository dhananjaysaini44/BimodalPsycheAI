package com.bimodalpsyche.backend.crisis.controller;

import com.bimodalpsyche.backend.crisis.dto.CrisisResourceResponse;
import com.bimodalpsyche.backend.crisis.service.CrisisSafetyService;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;

@RestController
@RequestMapping("/crisis")
public class CrisisResourceController {
    private final CrisisSafetyService crisisSafetyService;

    public CrisisResourceController(CrisisSafetyService crisisSafetyService) {
        this.crisisSafetyService = crisisSafetyService;
    }

    @GetMapping("/resources")
    public List<CrisisResourceResponse> getResources() {
        return crisisSafetyService.getActiveResources();
    }
}
