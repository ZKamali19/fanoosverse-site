# Fanoosverse Supabase Loader

Database integration and data loading component for the Fanoosverse project.

This module is responsible for connecting to the project's Supabase PostgreSQL database, inspecting its schema, and providing the foundation for loading normalized job advertisement data into the central database.

## 1. Overview

The Fanoosverse database stores structured job advertisement data extracted and normalized by the Data Extraction Pipeline.

The database currently consists of four main tables:

| Table | Description |
|---|---|
| `job_ads` | Stores normalized job advertisement records and their attributes. |
| `companies` | Stores canonical company entities. |
| `skills` | Stores canonical skill entities. |
| `job_skills` | Maps skills to job advertisements and defines their relationship types. |

## 2. Directory Structure

- `check_db.py`: Read-only database connection and schema inspection utility.
- `fanoosverse_supabase_database_documentation.html`: Detailed database schema documentation, including columns, constraints, relationships, and database configuration.
- `.gitignore`: Excludes local environments and sensitive configuration files.
- `pass.env`: Local database connection credentials. Must never be committed.
- `.venv/`: Local Python virtual environment. Must never be committed.

## 3. Database Architecture

The database uses PostgreSQL through Supabase.

Main relationships:

- Each company can be associated with multiple job advertisements.
- Each job advertisement can be associated with multiple skills.
- Each skill can be associated with multiple job advertisements.
- The `job_skills` table implements the many-to-many relationship between jobs and skills.

Supported skill relationship types:

- `required`
- `preferred`
- `ai_skill`
- `tool`
- `soft_skill`

Primary keys, foreign keys, unique constraints, and validation constraints are defined in the database.

Row Level Security (RLS) is enabled on all four tables. Database access depends on the connected PostgreSQL role and its permissions.

## 4. Requirements

- Python 3.12+
- PostgreSQL-compatible database connection
- `psycopg`
- `python-dotenv`

Install dependencies:

```bash
pip install "psycopg[binary]" python-dotenv
```

## 5. Configuration

Create a local `pass.env` file in this directory:

```env
DATABASE_URL=your_supabase_postgresql_connection_string
```

The connection string must remain private.

Never commit `pass.env`, database passwords, API keys, or other credentials.

## 6. Database Connection Check

Run:

```bash
python check_db.py
```

The script performs read-only checks, including:

- Database connection and current user.
- Table columns and data types.
- Nullability and default values.
- Row counts for all four tables.
- Skill relationship type distribution.
- Sample records (excluding large text fields).

The script does not insert, update, or delete database records.

## 7. Data Loading Considerations

Before implementing or running a data-loading process, ensure that:

1. Input records follow the latest normalized data schema.
2. Required database fields are populated.
3. Company records are resolved before assigning `company_id`.
4. Skill names are matched against canonical skill records.
5. Job-to-skill relationships use valid `relation_type` values.
6. Duplicate records are handled using the database's unique constraints.
7. Array fields are passed as PostgreSQL-compatible arrays.
8. Salary and age ranges satisfy database validation constraints.

The loading process must preserve referential integrity across all related tables.

## 8. Security

- Never commit `pass.env`.
- Never print or log database connection strings.
- Use read-only connections for inspection scripts.
- Use transactions for database write operations.
- Avoid destructive operations on production data.
- Verify database permissions before executing write operations.

## 9. Current Status

- [x] Supabase PostgreSQL connection established.
- [x] Database schema inspected.
- [x] Table relationships and constraints inspected.
- [x] RLS configuration inspected.
- [x] Database inspection utility implemented.
- [x] Database documentation prepared.
- [x] Initial normalized dataset mapped into the database.

Further development should focus on improving and maintaining the data-loading pipeline, validation, duplicate handling, and error management.

## 10. Related Components

- `sandbox/data_engineering/ManiYahyazadeh_DataExtractionPipeline`: Data extraction and normalization pipeline.
- `core/central_database_pipeline/database`: Existing central database integration components.

For detailed database definitions and constraints, refer to `fanoosverse_supabase_database_documentation.html`.
