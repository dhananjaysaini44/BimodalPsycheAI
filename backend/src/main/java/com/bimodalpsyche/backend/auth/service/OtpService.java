package com.bimodalpsyche.backend.auth.service;

import com.bimodalpsyche.backend.auth.dto.OtpVerificationRequest;
import com.bimodalpsyche.backend.auth.dto.SendOtpRequest;
import com.bimodalpsyche.backend.auth.exception.InvalidOtpException;
import com.bimodalpsyche.backend.auth.exception.TooManyRequestsException;
import com.bimodalpsyche.backend.auth.model.AccountSecurityAction;
import com.bimodalpsyche.backend.auth.model.OtpVerification;
import com.bimodalpsyche.backend.auth.repository.OtpVerificationRepository;
import com.bimodalpsyche.backend.auth.security.TokenHashUtil;
import com.bimodalpsyche.backend.user.exception.UserAlreadyExistsException;
import com.bimodalpsyche.backend.user.repository.UserRepository;
import jakarta.transaction.Transactional;
import org.springframework.stereotype.Service;

import java.security.SecureRandom;
import java.time.LocalDateTime;

@Service
public class OtpService {

    private static final int OTP_VALIDITY_MINUTES = 5;
    private static final int RESEND_COOLDOWN_SECONDS = 60;
    private static final int MAX_VERIFY_ATTEMPTS = 5;
    // How long a verified email may be used to complete registration
    public static final int REGISTRATION_WINDOW_MINUTES = 15;
    private static final String REGISTRATION_PURPOSE = "REGISTRATION";

    private final UserRepository userRepository;
    private final OtpVerificationRepository otpVerificationRepository;
    private final BrevoEmailClient emailClient;
    private final SecureRandom secureRandom=new SecureRandom();

    public OtpService(
            UserRepository userRepository,
            OtpVerificationRepository otpVerificationRepository,
            BrevoEmailClient emailClient
    ){
        this.userRepository=userRepository;
        this.otpVerificationRepository=otpVerificationRepository;
        this.emailClient=emailClient;
    }

    @Transactional
    public String sendOtp(SendOtpRequest request){
        String email= request.getEmail();

        if(userRepository.findByEmail(email).isPresent()) throw new UserAlreadyExistsException("User already exists.");

        OtpVerification verification=otpVerificationRepository.findByEmailForUpdate(email).orElse(new OtpVerification());

        // expiryTime - validity = when the last OTP was sent; blocks mail flooding and OTP re-rolling
        if(verification.getExpiryTime()!=null && verification.getOtpHash()!=null
                && verification.getExpiryTime().minusMinutes(OTP_VALIDITY_MINUTES)
                .plusSeconds(RESEND_COOLDOWN_SECONDS).isAfter(LocalDateTime.now())){
            throw new TooManyRequestsException("Please wait before requesting another OTP");
        }

        String otp=String.format("%06d",secureRandom.nextInt(1000000));
        verification.setEmail(email);
        verification.setExpiryTime(LocalDateTime.now().plusMinutes(OTP_VALIDITY_MINUTES));
        verification.setOtpHash(TokenHashUtil.hash(otp));
        verification.setVerified(false);
        verification.setPurpose(REGISTRATION_PURPOSE);
        verification.setAttemptCount(0);

        otpVerificationRepository.save(verification);
        emailClient.send(
                email,
                "OTP Verification",
                "Your OTP is: " + otp + "\n\n" + "This OTP is valid for " + OTP_VALIDITY_MINUTES + " minutes only."
        );
        return "Otp Sent Successfully";
    }

    @Transactional(dontRollbackOn = InvalidOtpException.class)
    public void verifyOtp(OtpVerificationRequest request){
        String email=request.getEmail();
        String otp=request.getOtp();

        OtpVerification verification=otpVerificationRepository.findByEmailForUpdate(email)
                .orElseThrow(()->new InvalidOtpException("Invalid OTP"));

        if(verification.getOtpHash()==null || !REGISTRATION_PURPOSE.equals(verification.getPurpose())) {
            throw new InvalidOtpException("Invalid OTP");
        }

        if(verification.getExpiryTime().isBefore(LocalDateTime.now())){
            throw new InvalidOtpException("OTP has expired");
        }

        if (!TokenHashUtil.matches(otp, verification.getOtpHash())) {
            verification.setAttemptCount(verification.getAttemptCount()+1);
            // Too many wrong guesses burns the OTP so it can't be brute-forced
            if(verification.getAttemptCount()>=MAX_VERIFY_ATTEMPTS){
                verification.setOtpHash(null);
                otpVerificationRepository.save(verification);
                throw new InvalidOtpException("Too many failed attempts. Please request a new OTP");
            }
            otpVerificationRepository.save(verification);
            throw new InvalidOtpException("Invalid OTP");
        }

        verification.setVerified(true);
        verification.setOtpHash(null);
        verification.setPurpose(null);
        verification.setExpiryTime(LocalDateTime.now().plusMinutes(REGISTRATION_WINDOW_MINUTES));
        otpVerificationRepository.save(verification);
    }

    @Transactional
    public String sendAccountActionOtp(String email, AccountSecurityAction action) {
        if (userRepository.findByEmail(email).isEmpty()) {
            throw new InvalidOtpException("Could not send an account verification code.");
        }

        OtpVerification verification = otpVerificationRepository.findByEmailForUpdate(email)
                .orElseGet(OtpVerification::new);
        if (verification.getExpiryTime() != null && verification.getOtpHash() != null
                && verification.getExpiryTime().minusMinutes(OTP_VALIDITY_MINUTES)
                .plusSeconds(RESEND_COOLDOWN_SECONDS).isAfter(LocalDateTime.now())) {
            throw new TooManyRequestsException("Please wait before requesting another OTP");
        }

        String otp = String.format("%06d", secureRandom.nextInt(1000000));
        verification.setEmail(email);
        verification.setExpiryTime(LocalDateTime.now().plusMinutes(OTP_VALIDITY_MINUTES));
        verification.setOtpHash(TokenHashUtil.hash(otp));
        verification.setPurpose(action.name());
        verification.setVerified(false);
        verification.setAttemptCount(0);

        otpVerificationRepository.save(verification);
        emailClient.send(
                email,
                "PsycheAI " + action.label() + " verification code",
                "Your " + action.label() + " verification code is: " + otp + "\n\n"
                        + "This code can authorize " + action.label() + " only. "
                        + "It expires in " + OTP_VALIDITY_MINUTES + " minutes. Do not share this code."
        );
        return "Verification code sent for " + action.label();
    }

    @org.springframework.transaction.annotation.Transactional(
            propagation = org.springframework.transaction.annotation.Propagation.REQUIRES_NEW,
            noRollbackFor = InvalidOtpException.class)
    public void verifyAndConsumeAccountActionOtp(
            String email,
            String otp,
            AccountSecurityAction expectedAction) {
        OtpVerification verification = otpVerificationRepository.findByEmailForUpdate(email)
                .orElseThrow(() -> new InvalidOtpException("Invalid OTP"));
        if (!expectedAction.name().equals(verification.getPurpose())
                || verification.getOtpHash() == null
                || verification.getExpiryTime().isBefore(LocalDateTime.now())) {
            throw new InvalidOtpException("Invalid OTP");
        }

        if (!TokenHashUtil.matches(otp, verification.getOtpHash())) {
            verification.setAttemptCount(verification.getAttemptCount() + 1);
            if (verification.getAttemptCount() >= MAX_VERIFY_ATTEMPTS) {
                verification.setOtpHash(null);
                verification.setPurpose(null);
            }
            otpVerificationRepository.save(verification);
            throw new InvalidOtpException("Invalid OTP");
        }

        verification.setOtpHash(null);
        verification.setPurpose(null);
        verification.setVerified(false);
        otpVerificationRepository.save(verification);
    }
}
