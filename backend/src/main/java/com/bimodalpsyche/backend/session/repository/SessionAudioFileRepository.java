package com.bimodalpsyche.backend.session.repository;

import com.bimodalpsyche.backend.session.model.SessionAudioFile;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Collection;
import java.util.List;
import java.util.Optional;

public interface SessionAudioFileRepository extends JpaRepository<SessionAudioFile, Long> {
    Optional<SessionAudioFile> findBySession_Id(Long sessionId);

    List<SessionAudioFile> findAllBySession_IdIn(Collection<Long> sessionIds);
}
