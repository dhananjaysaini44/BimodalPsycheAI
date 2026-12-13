package com.bimodalpsyche.backend.session.repository;

import com.bimodalpsyche.backend.crisis.model.CrisisEvent;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface CrisisEventRepository extends JpaRepository<CrisisEvent, Long> {
    void deleteAllBySession_Id(Long sessionId);

    boolean existsBySession_IdAndDetectionType(Long sessionId, String detectionType);

    boolean existsBySession_IdAndResolvedAtIsNull(Long sessionId);

    List<CrisisEvent> findAllBySession_IdAndResolvedAtIsNull(Long sessionId);
}
