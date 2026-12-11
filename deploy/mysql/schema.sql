CREATE DATABASE IF NOT EXISTS voice_risk_mvp CHARACTER SET utf8mb4;
USE voice_risk_mvp;

CREATE TABLE IF NOT EXISTS offline_tasks (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    call_id VARCHAR(128) NOT NULL UNIQUE,
    audio_path VARCHAR(512) NOT NULL,
    caller_number VARCHAR(128) NOT NULL DEFAULT '',
    callee_number VARCHAR(128) NOT NULL DEFAULT '',
    call_time_epoch BIGINT NOT NULL DEFAULT 0,
    status ENUM('pending','leased','succeeded','failed') NOT NULL DEFAULT 'pending',
    attempts INT UNSIGNED NOT NULL DEFAULT 0,
    error_message TEXT NULL,
    available_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    leased_until TIMESTAMP(3) NULL,
    completed_at TIMESTAMP(3) NULL,
    created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    created_by VARCHAR(64) NULL DEFAULT NULL,
    updated_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    updated_by VARCHAR(64) NULL DEFAULT NULL,
    KEY idx_offline_claim (status, available_at, leased_until),
    KEY idx_offline_parties (caller_number, callee_number)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS call_transcripts (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT UNIQUE,
    call_id VARCHAR(128) NOT NULL,
    transcript_id CHAR(64) NOT NULL,
    caller_number VARCHAR(128) NOT NULL DEFAULT '',
    callee_number VARCHAR(128) NOT NULL DEFAULT '',
    asr_model VARCHAR(255) NOT NULL,
    detected_language VARCHAR(32) NOT NULL DEFAULT 'tl-PH',
    segment_count INT UNSIGNED NOT NULL,
    transcript_data JSON NOT NULL,
    created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    created_by VARCHAR(64) NULL DEFAULT NULL,
    updated_at TIMESTAMP(3) NULL DEFAULT NULL ON UPDATE CURRENT_TIMESTAMP(3),
    updated_by VARCHAR(64) NULL DEFAULT NULL,
    PRIMARY KEY (call_id, transcript_id),
    KEY idx_transcript_parties (caller_number, callee_number),
    KEY idx_transcript_callee (callee_number)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS call_labels (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT UNIQUE,
    call_id VARCHAR(128) NOT NULL,
    result_version BIGINT UNSIGNED NOT NULL,
    caller_number VARCHAR(128) NOT NULL DEFAULT '',
    callee_number VARCHAR(128) NOT NULL DEFAULT '',
    transcript_id CHAR(64) NOT NULL,
    llm_used TINYINT(1) NOT NULL DEFAULT 0,
    ptp_flag TINYINT(1) NULL,
    ptp_amount DECIMAL(14,2) NULL,
    ptp_deadline VARCHAR(64) NULL,
    ptp_method VARCHAR(128) NULL,
    ptp_confidence DECIMAL(5,2) NULL,
    willingness_score DECIMAL(5,2) NULL,
    key_evidence JSON NULL,
    valid_contact TINYINT(1) NULL,
    contact_type VARCHAR(32) NULL,
    identity_verified TINYINT(1) NULL,
    contact_confidence DECIMAL(5,2) NULL,
    emotion_label VARCHAR(64) NULL,
    emotion_trend VARCHAR(32) NULL,
    risk_score DECIMAL(5,2) NULL,
    compliance_violation TINYINT(1) NULL,
    result_data JSON NOT NULL,
    created_at TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    created_by VARCHAR(64) NULL DEFAULT NULL,
    updated_at TIMESTAMP(3) NULL DEFAULT NULL ON UPDATE CURRENT_TIMESTAMP(3),
    updated_by VARCHAR(64) NULL DEFAULT NULL,
    PRIMARY KEY (call_id, result_version),
    KEY idx_labels_parties (caller_number, callee_number),
    KEY idx_labels_callee (callee_number),
    KEY idx_labels_ptp (ptp_flag, created_at),
    KEY idx_labels_compliance (compliance_violation, created_at),
    CONSTRAINT fk_labels_transcript FOREIGN KEY (call_id, transcript_id)
        REFERENCES call_transcripts (call_id, transcript_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
