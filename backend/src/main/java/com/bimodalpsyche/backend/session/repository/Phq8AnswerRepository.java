package com.bimodalpsyche.backend.session.repository;

import com.bimodalpsyche.backend.session.model.Phq8Answer;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface Phq8AnswerRepository extends JpaRepository<Phq8Answer, Long> {
    List<Phq8Answer> findAllBySession_IdOrderByItemNumberAsc(Long sessionId);

    long countBySession_Id(Long sessionId);

    void deleteAllBySession_Id(Long sessionId);

    void deleteAllBySession_IdIn(List<Long> sessionIds);
}
