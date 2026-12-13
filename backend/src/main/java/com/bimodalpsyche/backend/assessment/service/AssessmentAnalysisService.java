package com.bimodalpsyche.backend.assessment.service;

import com.bimodalpsyche.backend.assessment.model.AnalysisModality;
import com.bimodalpsyche.backend.assessment.model.Assessment;
import com.bimodalpsyche.backend.assessment.model.AssessmentAnalysisResult;
import com.bimodalpsyche.backend.assessment.model.Severity;
import com.bimodalpsyche.backend.assessment.repository.AssessmentAnalysisResultRepository;
import com.bimodalpsyche.backend.assessment.repository.AssessmentRepository;
import com.bimodalpsyche.backend.session.exception.InvalidSessionStateException;
import com.bimodalpsyche.backend.session.exception.MlAnalysisUnavailableException;
import com.bimodalpsyche.backend.session.exception.SessionNotFoundException;
import com.bimodalpsyche.backend.session.model.AssessmentSession;
import com.bimodalpsyche.backend.session.model.Phq8Answer;
import com.bimodalpsyche.backend.session.model.SessionPathway;
import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import com.bimodalpsyche.backend.session.repository.AssessmentSessionRepository;
import com.bimodalpsyche.backend.session.repository.Phq8AnswerRepository;
import com.bimodalpsyche.backend.session.repository.SessionAudioFileRepository;
import com.bimodalpsyche.backend.session.service.AudioStorageService;
import com.bimodalpsyche.backend.session.service.MlAnalysisClient;
import com.bimodalpsyche.backend.session.service.TextEncryptionService;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.List;

@Service
public class AssessmentAnalysisService {
    private final AssessmentSessionRepository sessionRepository;
    private final SessionAudioFileRepository sessionAudioFileRepository;
    private final AssessmentRepository assessmentRepository;
    private final AssessmentAnalysisResultRepository analysisResultRepository;
    private final MlAnalysisClient mlAnalysisClient;
    private final AudioStorageService audioStorageService;
    private final TextEncryptionService encryptionService;
    private final Phq8AnswerRepository phq8AnswerRepository;

    public AssessmentAnalysisService(
            AssessmentSessionRepository sessionRepository,
            SessionAudioFileRepository sessionAudioFileRepository,
            AssessmentRepository assessmentRepository,
            AssessmentAnalysisResultRepository analysisResultRepository,
            MlAnalysisClient mlAnalysisClient,
            AudioStorageService audioStorageService,
            TextEncryptionService encryptionService,
            Phq8AnswerRepository phq8AnswerRepository) {
        this.sessionRepository = sessionRepository;
        this.sessionAudioFileRepository = sessionAudioFileRepository;
        this.assessmentRepository = assessmentRepository;
        this.analysisResultRepository = analysisResultRepository;
        this.mlAnalysisClient = mlAnalysisClient;
        this.audioStorageService = audioStorageService;
        this.encryptionService = encryptionService;
        this.phq8AnswerRepository = phq8AnswerRepository;
    }

    @Transactional
    public AssessmentResponse analyze(Long sessionId, String email) {
        AssessmentSession session = sessionRepository.findByIdAndUser_EmailForUpdate(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        if (session.getStatus() != com.bimodalpsyche.backend.session.model.SessionStatus.COMPLETED) {
            throw new InvalidSessionStateException("Complete the session before generating assessment results.");
        }
        return assessmentRepository.findBySession_Id(sessionId)
                .map(this::response)
                .orElseGet(() -> analyzeAndSave(session));
    }

    @Transactional(readOnly = true)
    public AssessmentResponse get(Long sessionId, String email) {
        sessionRepository.findByIdAndUser_Email(sessionId, email)
                .orElseThrow(() -> new SessionNotFoundException("Session not found"));
        return assessmentRepository.findBySession_Id(sessionId)
                .map(this::response)
                .orElseThrow(() -> new SessionNotFoundException("Assessment result not found"));
    }

    private AssessmentResponse analyzeAndSave(AssessmentSession session) {
        if (session.getPathway() == SessionPathway.PHQ8) {
            return analyzePhq8AndSave(session);
        }
        if (session.getPathway() == SessionPathway.VOICE) {
            throw new InvalidSessionStateException(
                    "VOICE assessment must be generated during session completion.");
        }
        throw new InvalidSessionStateException("The session has no supported assessment pathway.");
    }

    public VoiceCompletionCheck analyzeVoiceForCompletion(
            Long sessionId, boolean includeCrisisSignal) {
        SessionAudioFile audioFile = sessionAudioFileRepository.findBySession_Id(sessionId)
                .orElseThrow(() -> new InvalidSessionStateException(
                        "The voice session has no interview audio."));

        byte[] interviewAudio;
        try {
            interviewAudio = audioStorageService.read(audioFile.getStoragePath());
        } catch (RuntimeException ex) {
            throw new MlAnalysisUnavailableException(
                    "The stored voice recording could not be read. No result was saved.", ex);
        }
        MlAnalysisClient.MultimodalAnalysisResult result;
        try {
            result = mlAnalysisClient.analyzeMultimodal(
                    interviewAudio, "session-" + sessionId + ".wav", includeCrisisSignal);
        } catch (MlAnalysisUnavailableException ex) {
            throw ex;
        } catch (RuntimeException ex) {
            throw new MlAnalysisUnavailableException(
                    "Voice assessment is unavailable. No result was saved; try again when audio processing and the ML service are ready.",
                    ex);
        } finally {
            java.util.Arrays.fill(interviewAudio, (byte) 0);
        }

        boolean crisisDetected = Boolean.TRUE.equals(result.crisisDetected())
                && Boolean.TRUE.equals(result.crisisScreeningPerformed());
        boolean crisisScreeningPerformed = Boolean.TRUE.equals(result.crisisScreeningPerformed());
        if (includeCrisisSignal && !crisisScreeningPerformed) {
            throw new MlAnalysisUnavailableException(
                    "No ASR transcript was available for crisis screening. Completion was not finalized and no assessment was saved.");
        }
        if (crisisDetected) {
            return new VoiceCompletionCheck(true, true, result);
        }

        return new VoiceCompletionCheck(false, crisisScreeningPerformed, result);
    }

    @Transactional
    public void saveVoiceAssessment(
            AssessmentSession session, MlAnalysisClient.MultimodalAnalysisResult result) {
        Assessment assessment = saveAssessment(session, result.score(), result.probability(),
                result.severityValue(), result.explanation());
        saveAnalysisResult(assessment, AnalysisModality.FUSION, result.score(), result.probability());
        analysisResultRepository.flush();
    }

    private AssessmentResponse analyzePhq8AndSave(AssessmentSession session) {
        List<Phq8Answer> answers = phq8AnswerRepository
                .findAllBySession_IdOrderByItemNumberAsc(session.getId());
        if (answers.size() != 8) {
            throw new InvalidSessionStateException("All eight PHQ-8 answers are required before scoring.");
        }

        int score = answers.stream()
                .mapToInt(answer -> Integer.parseInt(encryptionService.decrypt(answer.getAnswerScoreEncrypted())))
                .sum();
        Severity severity = phq8Severity(score);
        Assessment assessment = saveAssessment(session, (float) score, null, severity,
                "Deterministic PHQ-8 total score: " + score + "/24.");
        saveAnalysisResult(assessment, AnalysisModality.PHQ8, (float) score, null);
        analysisResultRepository.flush();
        return response(assessment);
    }

    private Assessment saveAssessment(
            AssessmentSession session, Float score, Float probability, Severity severity, String explanation) {
        Assessment assessment = new Assessment();
        assessment.setSession(session);
        assessment.setUser(session.getUser());
        assessment.setScore(score);
        assessment.setProbability(probability);
        assessment.setSeverity(severity);
        assessment.setExplanationEncrypted(explanation == null || explanation.isBlank()
                ? null : encryptionService.encrypt(explanation));
        assessment.setCompletedAt(LocalDateTime.now());
        return assessmentRepository.saveAndFlush(assessment);
    }

    private void saveAnalysisResult(
            Assessment assessment, AnalysisModality modality, Float score, Float probability) {
        AssessmentAnalysisResult row = new AssessmentAnalysisResult();
        row.setAssessment(assessment);
        row.setModality(modality);
        row.setScore(score);
        row.setProbability(probability);
        analysisResultRepository.save(row);
    }

    private AssessmentResponse response(Assessment assessment) {
        List<AnalysisResponse> analyses = analysisResultRepository
                .findAllByAssessment_IdOrderByIdAsc(assessment.getId()).stream()
                .map(row -> new AnalysisResponse(row.getModality(), row.getScore(), row.getProbability()))
                .toList();
        String explanation = assessment.getExplanationEncrypted() == null ? null
                : encryptionService.decrypt(assessment.getExplanationEncrypted());
        return new AssessmentResponse(assessment.getId(), assessment.getSession().getId(),
                assessment.getSession().getPathway(), assessment.getScore(),
                assessment.getProbability(), assessment.getSeverity(), explanation, analyses,
                assessment.getCompletedAt());
    }

    private static Severity phq8Severity(int score) {
        if (score <= 4) return Severity.MINIMAL;
        if (score <= 9) return Severity.MILD;
        if (score <= 14) return Severity.MODERATE;
        if (score <= 19) return Severity.MODERATELY_SEVERE;
        return Severity.SEVERE;
    }

    public record AssessmentResponse(
            Long id,
            Long sessionId,
            SessionPathway pathway,
            Float score,
            Float probability,
            Severity severity,
            String explanation,
            List<AnalysisResponse> analyses,
            LocalDateTime completedAt) {
    }

    public record VoiceCompletionCheck(
            boolean crisisDetected,
            boolean crisisScreeningPerformed,
            MlAnalysisClient.MultimodalAnalysisResult analysisResult) {
    }

    public record AnalysisResponse(AnalysisModality modality, Float score, Float probability) {
    }
}
