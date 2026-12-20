package com.bimodalpsyche.backend.auth.service;

import com.bimodalpsyche.backend.auth.exception.InvalidOtpException;
import com.bimodalpsyche.backend.auth.model.AccountSecurityAction;
import com.bimodalpsyche.backend.auth.model.OtpVerification;
import com.bimodalpsyche.backend.auth.repository.OtpVerificationRepository;
import com.bimodalpsyche.backend.auth.security.TokenHashUtil;
import com.bimodalpsyche.backend.user.model.User;
import com.bimodalpsyche.backend.user.repository.UserRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.time.LocalDateTime;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class OtpServiceAccountActionTest {
    private static final String EMAIL = "person@example.com";

    @Mock
    private UserRepository userRepository;
    @Mock
    private OtpVerificationRepository otpVerificationRepository;
    @Mock
    private BrevoEmailClient emailClient;

    private OtpService service;

    @BeforeEach
    void setUp() {
        service = new OtpService(userRepository, otpVerificationRepository, emailClient);
    }

    @Test
    void sendsAndHashesAnAccountActionCode() {
        when(userRepository.findByEmail(EMAIL)).thenReturn(Optional.of(new User()));
        when(otpVerificationRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.empty());

        assertEquals(
                "Verification code sent for password change",
                service.sendAccountActionOtp(EMAIL, AccountSecurityAction.PASSWORD_CHANGE));

        ArgumentCaptor<OtpVerification> savedOtp = ArgumentCaptor.forClass(OtpVerification.class);
        verify(otpVerificationRepository).save(savedOtp.capture());
        ArgumentCaptor<String> sentEmailBody = ArgumentCaptor.forClass(String.class);
        verify(emailClient).send(
                org.mockito.ArgumentMatchers.eq(EMAIL),
                org.mockito.ArgumentMatchers.eq("PsycheAI password change verification code"),
                sentEmailBody.capture()
        );
        String code = sentEmailBody.getValue().split("is: ")[1].split("\\s+")[0];
        assertEquals(AccountSecurityAction.PASSWORD_CHANGE.name(), savedOtp.getValue().getPurpose());
        assertEquals(TokenHashUtil.hash(code), savedOtp.getValue().getOtpHash());
        assertNotEquals(code, savedOtp.getValue().getOtpHash());
    }

    @Test
    void consumesAValidActionCodeOnce() {
        OtpVerification verification = validAccountOtp(
                "123456", AccountSecurityAction.ACCOUNT_DELETION);
        when(otpVerificationRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(verification));

        service.verifyAndConsumeAccountActionOtp(
                EMAIL, "123456", AccountSecurityAction.ACCOUNT_DELETION);

        assertNull(verification.getOtpHash());
        assertNull(verification.getPurpose());
        verify(otpVerificationRepository).save(verification);
    }

    @Test
    void passwordChangeCodeCannotAuthorizeAccountDeletion() {
        OtpVerification verification = validAccountOtp(
                "123456", AccountSecurityAction.PASSWORD_CHANGE);
        when(otpVerificationRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(verification));

        InvalidOtpException exception = assertThrows(InvalidOtpException.class,
                () -> service.verifyAndConsumeAccountActionOtp(
                        EMAIL, "123456", AccountSecurityAction.ACCOUNT_DELETION));

        assertEquals("Invalid OTP", exception.getMessage());
        assertEquals(AccountSecurityAction.PASSWORD_CHANGE.name(), verification.getPurpose());
        assertEquals(TokenHashUtil.hash("123456"), verification.getOtpHash());
        verify(otpVerificationRepository, never()).save(verification);
    }

    @Test
    void burnsTheCodeAfterFiveIncorrectAttempts() {
        OtpVerification verification = validAccountOtp(
                "123456", AccountSecurityAction.PASSWORD_CHANGE);
        when(otpVerificationRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(verification));

        for (int attempt = 0; attempt < 5; attempt++) {
            assertThrows(InvalidOtpException.class,
                    () -> service.verifyAndConsumeAccountActionOtp(
                            EMAIL, "654321", AccountSecurityAction.PASSWORD_CHANGE));
        }

        assertEquals(5, verification.getAttemptCount());
        assertNull(verification.getOtpHash());
        assertNull(verification.getPurpose());
        verify(otpVerificationRepository, org.mockito.Mockito.times(5)).save(verification);
    }

    private static OtpVerification validAccountOtp(String code, AccountSecurityAction action) {
        OtpVerification verification = new OtpVerification();
        verification.setEmail(EMAIL);
        verification.setPurpose(action.name());
        verification.setOtpHash(TokenHashUtil.hash(code));
        verification.setExpiryTime(LocalDateTime.now().plusMinutes(5));
        verification.setAttemptCount(0);
        return verification;
    }
}
