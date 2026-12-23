-- Why a run was held for review (hidden = 1). NULL for runs that passed every
-- plausibility check. See web/src/verify.js and docs/ANTI_GAMING.md.
ALTER TABLE runs ADD COLUMN quarantine TEXT;
