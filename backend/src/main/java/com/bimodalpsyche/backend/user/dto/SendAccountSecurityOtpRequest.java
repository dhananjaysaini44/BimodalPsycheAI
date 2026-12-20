package com.bimodalpsyche.backend.user.dto;

import com.bimodalpsyche.backend.auth.model.AccountSecurityAction;
import jakarta.validation.constraints.NotNull;
import lombok.Getter;
import lombok.Setter;

@Getter
@Setter
public class SendAccountSecurityOtpRequest {
    @NotNull
    private AccountSecurityAction action;
}
