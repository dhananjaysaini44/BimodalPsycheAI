DROP TABLE IF EXISTS family_history;
DROP TABLE IF EXISTS medical_history;

ALTER TABLE users
    DROP COLUMN family_history_completed,
    DROP COLUMN medical_profile_completed,
    DROP COLUMN working_hours_per_week,
    DROP COLUMN phone_number,
    DROP COLUMN job_title;
