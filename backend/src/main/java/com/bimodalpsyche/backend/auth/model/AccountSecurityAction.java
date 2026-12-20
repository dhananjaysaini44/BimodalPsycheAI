package com.bimodalpsyche.backend.auth.model;

public enum AccountSecurityAction {
    PASSWORD_CHANGE("password change"),
    ACCOUNT_DELETION("account deletion");

    private final String label;

    AccountSecurityAction(String label) {
        this.label = label;
    }

    public String label() {
        return label;
    }
}
