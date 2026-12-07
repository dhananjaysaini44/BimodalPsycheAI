DROP TABLE IF EXISTS phq8_answers;
DELETE FROM crisis_events;
DELETE FROM turn_analysis;
DELETE FROM session_turns;
DELETE FROM assessment_analysis_results;
DELETE FROM assessments;
DELETE FROM assessment_sessions;

SET @pathway_column_exists = (
    SELECT COUNT(*)
    FROM information_schema.columns
    WHERE table_schema = DATABASE()
      AND table_name = 'assessment_sessions'
      AND column_name = 'pathway'
);

SET @pathway_migration = IF(
    @pathway_column_exists = 0,
    'ALTER TABLE assessment_sessions ADD COLUMN pathway VARCHAR(16) NOT NULL',
    'ALTER TABLE assessment_sessions MODIFY COLUMN pathway VARCHAR(16) NOT NULL'
);

PREPARE pathway_statement FROM @pathway_migration;
EXECUTE pathway_statement;
DEALLOCATE PREPARE pathway_statement;

ALTER TABLE assessment_analysis_results
    MODIFY COLUMN modality ENUM('FUSION', 'PHQ8', 'TEXT', 'VOICE') NOT NULL;

ALTER TABLE assessments
    MODIFY COLUMN severity ENUM(
        'HIGH',
        'LOW',
        'MILD',
        'MINIMAL',
        'MODERATE',
        'MODERATELY_SEVERE',
        'SEVERE'
    ) NULL;

CREATE TABLE phq8_answers (
    id BIGINT NOT NULL AUTO_INCREMENT,
    session_id BIGINT NOT NULL,
    item_number INT NOT NULL,
    answer_score_encrypted VARCHAR(100) NOT NULL,
    created_at DATETIME(6) NOT NULL,
    updated_at DATETIME(6) NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT uq_phq8_answers_session_item UNIQUE (session_id, item_number),
    CONSTRAINT fk_phq8_answers_session FOREIGN KEY (session_id)
        REFERENCES assessment_sessions (id) ON DELETE CASCADE,
    CONSTRAINT chk_phq8_item_number CHECK (item_number BETWEEN 1 AND 8)
);
