-- Whether a session plans first: `autopilot` or `plan`, the person's choice.
--
-- This is NOT `sessions.mode`. That column is attended or unattended, the
-- harness's record of whether anyone is watching a run, and it moves on its
-- own (a plan approval flips it, a terminal hands it back). `work_mode` is set
-- only by the person and nothing resets it.
--
-- `autopilot` works directly on each message; the plan gate is entered only
-- when the person asks for a plan. `plan` asks for a plan before the work,
-- parks on it, and runs it once approved. Neither changes how a gated tool
-- call is answered: a `requires_approval` call parks in both.
--
-- Every existing session becomes `autopilot`, which is what each of them
-- already did: an ordinary chat turn acted without a plan in front of it.

BEGIN;

ALTER TABLE sessions
    ADD COLUMN work_mode TEXT NOT NULL DEFAULT 'autopilot'
    CHECK (work_mode IN ('autopilot', 'plan'));

-- The human asked for a plan (the run button's goal, a reply on a plan card, a
-- message in plan mode) and no plan has been proposed since. Stored, not held
-- in the process, so a stopped and resumed turn, a turn that asks a question
-- first, a reopened window or a restart still parks on the plan it owes.
ALTER TABLE sessions
    ADD COLUMN plan_requested BOOLEAN NOT NULL DEFAULT false;

COMMENT ON COLUMN sessions.plan_requested IS
    'True from a plan request until a plan is proposed: the plan gate stays '
    'open across stop, resume, an answered question and a restart.';

COMMENT ON COLUMN sessions.work_mode IS
    'autopilot or plan: whether a turn proposes a plan and waits for approval '
    'before working. Set only by the person. Independent of mode, and of the '
    'approval a gated tool call needs.';

COMMIT;
