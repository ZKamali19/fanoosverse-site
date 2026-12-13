-- Aligns an existing `job_ads` table with the schema declared in
-- `database/postgres_store.py` (CREATE_TABLES_SQL).
--
-- Why: an older database used `text[]` columns and lacked the five skill
-- columns plus `raw_json`. `CREATE TABLE IF NOT EXISTS` cannot fix that, so
-- this migration is idempotent and safe to re-run.
--
-- Usage:
--   psql "$POSTGRES_DSN" -f database/migrations/001_align_job_ads_with_pipeline_schema.sql

BEGIN;

ALTER TABLE public.job_ads
    ADD COLUMN IF NOT EXISTS skills_required  JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS skills_preferred JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS ai_skills        JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS tools            JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS soft_skills      JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS raw_json         JSONB NOT NULL DEFAULT '{}'::jsonb;

DO $migration$
DECLARE
    -- Old columns that were NOT NULL with a '{}'::text[] default.
    not_null_cols CONSTANT text[] := ARRAY[
        'seniority', 'work_mode', 'language', 'benefits',
        'education', 'education_degree', 'education_field',
        'military_service_requirement', 'gender_requirement',
        'evidence_notes', 'candidate_new_skill'
    ];
    -- Old nullable column, no default.
    nullable_cols CONSTANT text[] := ARRAY['employment_type'];
    col  text;
    typ  text;
BEGIN
    FOREACH col IN ARRAY not_null_cols LOOP
        SELECT c.udt_name INTO typ
        FROM information_schema.columns c
        WHERE c.table_schema = 'public'
          AND c.table_name = 'job_ads'
          AND c.column_name = col;

        IF typ IS NOT NULL AND typ <> 'jsonb' THEN
            EXECUTE format('ALTER TABLE public.job_ads ALTER COLUMN %I DROP DEFAULT', col);
            EXECUTE format(
                'ALTER TABLE public.job_ads ALTER COLUMN %I TYPE jsonb USING to_jsonb(%I)',
                col, col
            );
            EXECUTE format(
                'ALTER TABLE public.job_ads ALTER COLUMN %I SET DEFAULT ''[]''::jsonb', col
            );
        END IF;
    END LOOP;

    FOREACH col IN ARRAY nullable_cols LOOP
        SELECT c.udt_name INTO typ
        FROM information_schema.columns c
        WHERE c.table_schema = 'public'
          AND c.table_name = 'job_ads'
          AND c.column_name = col;

        IF typ IS NOT NULL AND typ <> 'jsonb' THEN
            EXECUTE format('ALTER TABLE public.job_ads ALTER COLUMN %I DROP DEFAULT', col);
            EXECUTE format(
                'ALTER TABLE public.job_ads ALTER COLUMN %I TYPE jsonb USING to_jsonb(%I)',
                col, col
            );
        END IF;
    END LOOP;
END
$migration$;

COMMIT;
