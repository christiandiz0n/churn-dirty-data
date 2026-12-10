DROP TABLE IF EXISTS results, customers_quarantine, customers_cleaned, customers_dirty,
                     splits, versions, customers_clean CASCADE;

CREATE TABLE customers_clean (
    customer_id       INT PRIMARY KEY,
    surname           TEXT,
    credit_score      INT           NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    geography         TEXT          NOT NULL CHECK (geography IN ('France', 'Spain', 'Germany')),
    gender            TEXT          NOT NULL CHECK (gender IN ('Female', 'Male')),
    age               INT           NOT NULL CHECK (age BETWEEN 18 AND 100),
    tenure            INT           NOT NULL CHECK (tenure BETWEEN 0 AND 10),
    balance           NUMERIC(12,2) NOT NULL CHECK (balance >= 0),
    num_of_products   INT           NOT NULL CHECK (num_of_products BETWEEN 1 AND 4),
    has_cr_card       SMALLINT      NOT NULL CHECK (has_cr_card IN (0, 1)),
    is_active_member  SMALLINT      NOT NULL CHECK (is_active_member IN (0, 1)),
    estimated_salary  NUMERIC(12,2) NOT NULL CHECK (estimated_salary >= 0),
    exited            SMALLINT      NOT NULL CHECK (exited IN (0, 1))
);

CREATE TABLE versions (
    version_id  SERIAL PRIMARY KEY,
    error_type  TEXT    NOT NULL CHECK (error_type IN ('missing', 'duplicate', 'format', 'label')),
    mechanism   TEXT    NOT NULL,
    amount      NUMERIC NOT NULL,
    gen_seed    INT     NOT NULL,
    UNIQUE (error_type, mechanism, amount)
);

CREATE TABLE customers_dirty (
    version_id        INT NOT NULL REFERENCES versions(version_id),
    row_id            INT NOT NULL,
    customer_id       INT,
    surname           TEXT,
    credit_score      INT,
    geography         TEXT,
    gender            TEXT,
    age               INT,
    tenure            INT,
    balance           NUMERIC(12,2),
    num_of_products   INT,
    has_cr_card       SMALLINT,
    is_active_member  SMALLINT,
    estimated_salary  NUMERIC(12,2),
    exited            SMALLINT,
    PRIMARY KEY (version_id, row_id)
);
CREATE INDEX idx_dirty_customer ON customers_dirty (version_id, customer_id);

CREATE TABLE splits (
    seed        INT NOT NULL,
    customer_id INT NOT NULL REFERENCES customers_clean(customer_id),
    is_train    BOOLEAN NOT NULL,
    PRIMARY KEY (seed, customer_id)
);

CREATE TABLE customers_cleaned (
    version_id        INT NOT NULL REFERENCES versions(version_id),
    method            TEXT NOT NULL,
    seed              INT NOT NULL,
    row_id            INT NOT NULL,
    customer_id       INT           NOT NULL,
    credit_score      INT           NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    geography         TEXT          NOT NULL CHECK (geography IN ('France', 'Spain', 'Germany')),
    gender            TEXT          NOT NULL CHECK (gender IN ('Female', 'Male')),
    age               INT           NOT NULL CHECK (age BETWEEN 18 AND 100),
    tenure            INT           NOT NULL CHECK (tenure BETWEEN 0 AND 10),
    balance           NUMERIC(12,2) NOT NULL CHECK (balance >= 0),
    num_of_products   INT           NOT NULL CHECK (num_of_products BETWEEN 1 AND 4),
    has_cr_card       SMALLINT      NOT NULL CHECK (has_cr_card IN (0, 1)),
    is_active_member  SMALLINT      NOT NULL CHECK (is_active_member IN (0, 1)),
    estimated_salary  NUMERIC(12,2) NOT NULL CHECK (estimated_salary >= 0),
    exited            SMALLINT      NOT NULL CHECK (exited IN (0, 1)),
    PRIMARY KEY (version_id, method, seed, row_id)
);

CREATE TABLE customers_quarantine (
    version_id  INT  NOT NULL,
    method      TEXT NOT NULL,
    seed        INT  NOT NULL,
    row_id      INT  NOT NULL,
    reason      TEXT NOT NULL,
    PRIMARY KEY (version_id, method, seed, row_id)
);

CREATE TABLE results (
    result_id   SERIAL PRIMARY KEY,
    version_id  INT REFERENCES versions(version_id),
    method      TEXT NOT NULL,
    model       TEXT NOT NULL,
    seed        INT  NOT NULL,
    n_train     INT  NOT NULL,
    f1          DOUBLE PRECISION,
    roc_auc     DOUBLE PRECISION,
    pr_auc      DOUBLE PRECISION,
    clean_secs  DOUBLE PRECISION
);
