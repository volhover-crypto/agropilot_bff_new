-- TASK-004: Фундамент RBAC
-- Миграция: 003_rbac_foundation
-- Дата: 2026-07-06
-- Примечание: NO-OP для существующих пользователей —
-- ограничения не включаются, только структура

BEGIN;

-- 1. Таблица ролей
CREATE TABLE agropilot.roles (
    id          text        NOT NULL,
    name        text        NOT NULL,
    description text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT roles_pkey PRIMARY KEY (id)
);

-- 2. Базовые роли
INSERT INTO agropilot.roles (id, name, description) VALUES
    ('techdirector', 'Техдиректор', 'Полный доступ, can_confirm=true'),
    ('manager',      'Менеджер',    'Управление сделками и клиентами'),
    ('executor',     'Исполнитель', 'Выполнение задач'),
    ('client',       'Клиент',      'Просмотр своих данных'),
    ('guest',        'Гость',       'Только чтение публичных данных');

-- 3. Таблица прав (разрешений)
CREATE TABLE agropilot.permissions (
    id          text        NOT NULL,
    module      text        NOT NULL,
    action      text        NOT NULL,
    description text,
    CONSTRAINT permissions_pkey PRIMARY KEY (id)
);

-- 4. Базовые права по модулям из RBAC-аудита
INSERT INTO agropilot.permissions (id, module, action) VALUES
    ('deals:read',        'deals',    'read'),
    ('deals:create',      'deals',    'create'),
    ('deals:update',      'deals',    'update'),
    ('deals:delete',      'deals',    'delete'),
    ('deals:approve',     'deals',    'approve'),
    ('clients:read',      'clients',  'read'),
    ('clients:create',    'clients',  'create'),
    ('clients:update',    'clients',  'update'),
    ('tasks:read',        'tasks',    'read'),
    ('tasks:create',      'tasks',    'create'),
    ('tasks:update',      'tasks',    'update'),
    ('reports:read',      'reports',  'read'),
    ('reports:create',    'reports',  'create'),
    ('inbox:read',        'inbox',    'read'),
    ('inbox:read:full',   'inbox',    'read_full_pii'),
    ('settings:read',     'settings', 'read'),
    ('settings:update',   'settings', 'update'),
    ('team:read',         'team',     'read'),
    ('team:manage',       'team',     'manage');

-- 5. Связующая таблица роль-права
CREATE TABLE agropilot.role_permissions (
    role_id       text NOT NULL REFERENCES agropilot.roles(id),
    permission_id text NOT NULL REFERENCES agropilot.permissions(id),
    CONSTRAINT role_permissions_pkey PRIMARY KEY (role_id, permission_id)
);

-- 6. Права для ТЕХДИРЕКТОРА (все права)
INSERT INTO agropilot.role_permissions (role_id, permission_id)
SELECT 'techdirector', id FROM agropilot.permissions;

-- 7. Права для МЕНЕДЖЕРА
INSERT INTO agropilot.role_permissions (role_id, permission_id) VALUES
    ('manager', 'deals:read'),
    ('manager', 'deals:create'),
    ('manager', 'deals:update'),
    ('manager', 'clients:read'),
    ('manager', 'clients:create'),
    ('manager', 'clients:update'),
    ('manager', 'tasks:read'),
    ('manager', 'tasks:create'),
    ('manager', 'tasks:update'),
    ('manager', 'reports:read'),
    ('manager', 'reports:create'),
    ('manager', 'inbox:read');

-- 8. Права для ИСПОЛНИТЕЛЯ
INSERT INTO agropilot.role_permissions (role_id, permission_id) VALUES
    ('executor', 'deals:read'),
    ('executor', 'tasks:read'),
    ('executor', 'tasks:update'),
    ('executor', 'reports:create'),
    ('executor', 'inbox:read');

-- 9. Права для ГОСТЯ
INSERT INTO agropilot.role_permissions (role_id, permission_id) VALUES
    ('guest', 'deals:read'),
    ('guest', 'tasks:read');

-- 10. Добавить role_id в team
ALTER TABLE agropilot.team
    ADD COLUMN role_id text REFERENCES agropilot.roles(id);

-- 11. Проставить role_id существующим пользователям
UPDATE agropilot.team
    SET role_id = 'techdirector'
    WHERE can_confirm = true;

-- 12. Индексы
CREATE INDEX idx_role_permissions_role
    ON agropilot.role_permissions(role_id);

CREATE INDEX idx_team_role
    ON agropilot.team(role_id)
    WHERE role_id IS NOT NULL;

COMMIT;