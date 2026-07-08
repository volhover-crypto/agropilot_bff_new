-- TASK-002: Добавить таблицу клиентов и привязку к сделкам
-- Миграция: 002_add_clients
-- Дата: 2026-07-06

BEGIN;

-- 1. Создать таблицу клиентов
CREATE TABLE agropilot.clients (
    id                  uuid            NOT NULL DEFAULT gen_random_uuid(),
    created_at          timestamptz     NOT NULL DEFAULT now(),
    updated_at          timestamptz     NOT NULL DEFAULT now(),
    created_by          text            NOT NULL,
    archived_at         timestamptz,
    name                text            NOT NULL,
    phone               text,
    email               text,
    company             text,
    region              text,
    industry            agropilot.industry,
    notes               text,
    needs_review        boolean         NOT NULL DEFAULT false,
    search_vector       tsvector,
    CONSTRAINT clients_pkey PRIMARY KEY (id)
);

-- 2. Добавить client_id в deals
ALTER TABLE agropilot.deals
    ADD COLUMN client_id uuid REFERENCES agropilot.clients(id);

-- 3. Добавить needs_review в deals
--    (флаг для сделок без клиента созданных ПЕТРУШКОЙ)
ALTER TABLE agropilot.deals
    ADD COLUMN needs_review boolean NOT NULL DEFAULT false;

-- 4. Индексы
CREATE INDEX idx_clients_name
    ON agropilot.clients(name);

CREATE INDEX idx_clients_phone
    ON agropilot.clients(phone)
    WHERE phone IS NOT NULL;

CREATE INDEX idx_clients_search
    ON agropilot.clients USING gin(search_vector);

CREATE INDEX idx_deals_client
    ON agropilot.deals(client_id)
    WHERE client_id IS NOT NULL;

CREATE INDEX idx_deals_needs_review
    ON agropilot.deals(needs_review)
    WHERE needs_review = true;

-- 5. Триггер для updated_at на clients
CREATE TRIGGER set_updated_at
    BEFORE UPDATE ON agropilot.clients
    FOR EACH ROW EXECUTE FUNCTION agropilot.trigger_updated_at();

-- 6. Триггер для search_vector на clients
CREATE OR REPLACE FUNCTION agropilot.update_clients_search()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.search_vector :=
        setweight(to_tsvector('russian', COALESCE(NEW.name, '')), 'A') ||
        setweight(to_tsvector('russian', COALESCE(NEW.company, '')), 'B') ||
        setweight(to_tsvector('russian', COALESCE(NEW.region, '')), 'C') ||
        setweight(to_tsvector('russian', COALESCE(NEW.notes, '')), 'D');
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_clients_search
    BEFORE INSERT OR UPDATE ON agropilot.clients
    FOR EACH ROW EXECUTE FUNCTION agropilot.update_clients_search();

COMMIT;