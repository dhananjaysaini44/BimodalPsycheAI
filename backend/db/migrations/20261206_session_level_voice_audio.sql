DROP TABLE IF EXISTS audio_files;

CREATE TABLE session_audio_files (
    id BIGINT NOT NULL AUTO_INCREMENT,
    session_id BIGINT NOT NULL,
    storage_path VARCHAR(500) NOT NULL,
    original_filename VARCHAR(255),
    mime_type VARCHAR(100) NOT NULL,
    file_size BIGINT,
    encryption_version VARCHAR(50),
    encrypted_at DATETIME(6),
    created_at DATETIME(6) NOT NULL,
    PRIMARY KEY (id),
    CONSTRAINT uq_session_audio_files_session UNIQUE (session_id),
    CONSTRAINT fk_session_audio_files_session FOREIGN KEY (session_id)
        REFERENCES assessment_sessions (id) ON DELETE CASCADE
);
