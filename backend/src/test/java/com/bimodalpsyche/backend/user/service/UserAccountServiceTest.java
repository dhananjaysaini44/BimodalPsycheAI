package com.bimodalpsyche.backend.user.service;

import com.bimodalpsyche.backend.assessment.repository.AssessmentAnalysisResultRepository;
import com.bimodalpsyche.backend.assessment.repository.AssessmentRepository;
import com.bimodalpsyche.backend.auth.service.OtpService;
import com.bimodalpsyche.backend.auth.model.AccountSecurityAction;
import com.bimodalpsyche.backend.auth.repository.OtpVerificationRepository;
import com.bimodalpsyche.backend.auth.repository.RefreshTokenRepository;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.CrisisEventRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.session.repository.SessionTurnRepository;
import com.bimodalpsyche.backend.session.repository.TurnAnalysisRepository;
import com.bimodalpsyche.backend.session.service.AudioStorageService;
import com.bimodalpsyche.backend.user.dto.UpdateProfileRequest;
import com.bimodalpsyche.backend.user.dto.ChangePasswordRequest;
import com.bimodalpsyche.backend.user.model.EmploymentType;
import com.bimodalpsyche.backend.user.model.Gender;
import com.bimodalpsyche.backend.user.model.MaritalStatus;
import com.bimodalpsyche.backend.user.model.User;
import com.bimodalpsyche.backend.user.repository.UserRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.util.ReflectionTestUtils;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class UserAccountServiceTest {
    private static final String EMAIL = "person@example.com";

    @Mock
    private UserRepository userRepository;
    @Mock
    private PasswordEncoder passwordEncoder;
    @Mock
    private OtpService otpService;
    @Mock
    private AssessmentSessionRepository sessionRepository;
    @Mock
    private SessionTurnRepository turnRepository;
    @Mock
    private SessionAudioFileRepository sessionAudioFileRepository;
    @Mock
    private TurnAnalysisRepository turnAnalysisRepository;
    @Mock
    private CrisisEventRepository crisisEventRepository;
    @Mock
    private Phq8AnswerRepository phq8AnswerRepository;
    @Mock
    private AssessmentRepository assessmentRepository;
    @Mock
    private AssessmentAnalysisResultRepository assessmentAnalysisResultRepository;
    @Mock
    private RefreshTokenRepository refreshTokenRepository;
    @Mock
    private OtpVerificationRepository otpVerificationRepository;
    @Mock
    private AudioStorageService audioStorageService;

    private UserAccountService service;

    @BeforeEach
    void setUp() {
        service = new UserAccountService(
                userRepository, passwordEncoder, otpService, sessionRepository, turnRepository,
                sessionAudioFileRepository, turnAnalysisRepository, crisisEventRepository,
                phq8AnswerRepository,
                assessmentRepository, assessmentAnalysisResultRepository,
                refreshTokenRepository, otpVerificationRepository, audioStorageService);
    }

    @Test
    void profileUpdateLeavesEmailAndServerManagedConsentUnchanged() throws Exception {
        User user = new User();
        user.setId(17L);
        user.setEmail(EMAIL);
        user.setPassword("encoded-password");
        user.setTermsVersion("terms-v1");
        user.setTermsAcceptedAt(LocalDateTime.parse("2026-01-01T10:00:00"));
        user.setEmailVerified(true);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(userRepository.save(user)).thenReturn(user);
        UpdateProfileRequest request = new UpdateProfileRequest();
        ReflectionTestUtils.setField(request, "firstName", "New");
        ReflectionTestUtils.setField(request, "lastName", "Name");
        ReflectionTestUtils.setField(request, "dateOfBirth", LocalDate.of(1990, 1, 1));
        ReflectionTestUtils.setField(request, "gender", Gender.OTHERS);
        ReflectionTestUtils.setField(request, "maritalStatus", MaritalStatus.SINGLE);
        ReflectionTestUtils.setField(request, "employmentType", EmploymentType.EMPLOYED);

        UserAccountService.ProfileResponse result = service.updateProfile(EMAIL, request);

        assertEquals(EMAIL, result.email());
        assertEquals("New", result.firstName());
        assertEquals(LocalDate.of(1990, 1, 1), result.dateOfBirth());
        assertEquals("terms-v1", user.getTermsVersion());
        assertEquals(LocalDateTime.parse("2026-01-01T10:00:00"), user.getTermsAcceptedAt());
        assertTrue(user.isEmailVerified());
    }

    @Test
    void accountDeletionRequiresCorrectPasswordBeforeRemovingData() {
        User user = new User();
        user.setId(17L);
        user.setEmail(EMAIL);
        user.setPassword("encoded-password");
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(passwordEncoder.matches("incorrect", user.getPassword())).thenReturn(false);

        assertThrows(BadCredentialsException.class,
                () -> service.deleteAccount(EMAIL, "incorrect", "123456"));

        verify(userRepository, never()).delete(user);
        verify(refreshTokenRepository, never()).deleteByUser(user);
    }

    @Test
    void accountDeletionRemovesRefreshSessionAndOtpWithTheUser() {
        User user = new User();
        user.setId(17L);
        user.setEmail(EMAIL);
        user.setPassword("encoded-password");
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(passwordEncoder.matches("correct", user.getPassword())).thenReturn(true);
        when(sessionRepository.findAllByUser_Id(user.getId())).thenReturn(List.of());
        service.deleteAccount(EMAIL, "correct", "123456");

        verify(otpService).verifyAndConsumeAccountActionOtp(
                EMAIL, "123456", AccountSecurityAction.ACCOUNT_DELETION);
        verify(refreshTokenRepository).deleteByUser(user);
        verify(otpVerificationRepository).deleteByEmail(EMAIL);
        verify(userRepository).delete(user);
    }

    @Test
    void passwordChangeRequiresPasswordChangeCode() throws Exception {
        User user = new User();
        user.setEmail(EMAIL);
        user.setPassword("encoded-password");
        ChangePasswordRequest request = new ChangePasswordRequest();
        ReflectionTestUtils.setField(request, "currentPassword", "correct");
        ReflectionTestUtils.setField(request, "newPassword", "new-password");
        ReflectionTestUtils.setField(request, "otp", "123456");
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(passwordEncoder.matches("correct", user.getPassword())).thenReturn(true);
        when(passwordEncoder.encode("new-password")).thenReturn("new-encoded-password");
        when(userRepository.save(user)).thenReturn(user);

        service.changePassword(EMAIL, request);

        verify(otpService).verifyAndConsumeAccountActionOtp(
                EMAIL, "123456", AccountSecurityAction.PASSWORD_CHANGE);
        verify(otpVerificationRepository).deleteByEmail(EMAIL);
        verify(refreshTokenRepository).deleteByUser(user);
    }

    @Test
    void accountDeletionRemovesPhq8AnswersBeforeDeletingSessions() {
        User user = new User();
        user.setId(17L);
        user.setEmail(EMAIL);
        user.setPassword("encoded-password");
        AssessmentSession session = new AssessmentSession();
        session.setId(42L);
        when(userRepository.findByEmailForUpdate(EMAIL)).thenReturn(Optional.of(user));
        when(passwordEncoder.matches("correct", user.getPassword())).thenReturn(true);
        when(sessionRepository.findAllByUser_Id(user.getId())).thenReturn(List.of(session));
        when(turnRepository.findAllBySession_IdOrderByTurnNumberAsc(42L)).thenReturn(List.of());
        when(sessionAudioFileRepository.findAllBySession_IdIn(List.of(42L))).thenReturn(List.of());
        when(assessmentRepository.findAllBySession_IdIn(List.of(42L))).thenReturn(List.of());

        service.deleteAccount(EMAIL, "correct", "123456");

        org.mockito.InOrder order = org.mockito.Mockito.inOrder(phq8AnswerRepository, sessionRepository);
        order.verify(phq8AnswerRepository).deleteAllBySession_IdIn(List.of(42L));
        order.verify(sessionRepository).deleteAll(List.of(session));
    }
}
