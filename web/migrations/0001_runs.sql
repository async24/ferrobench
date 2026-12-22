CREATE TABLE runs (
  -- SHA-256 of the signed report, which also blocks duplicates.
  id TEXT PRIMARY KEY,
  submitted_at INTEGER NOT NULL,
  run_at INTEGER NOT NULL,
  nickname TEXT NOT NULL,
  key_id TEXT NOT NULL,
  workload INTEGER NOT NULL,
  cpu TEXT NOT NULL,
  gpu TEXT NOT NULL,
  os TEXT NOT NULL,
  overall REAL NOT NULL,
  score_cpu REAL NOT NULL,
  score_memory REAL NOT NULL,
  score_gpu REAL NOT NULL,
  score_storage REAL NOT NULL,
  flags INTEGER NOT NULL,
  -- Set to 1 to take an entry off the site while still blocking a resubmit.
  hidden INTEGER NOT NULL DEFAULT 0,
  -- The signed report, exactly as received.
  report TEXT NOT NULL
);
CREATE INDEX runs_overall ON runs (workload, hidden, overall DESC);
