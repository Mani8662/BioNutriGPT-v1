# E6 state-transition verification

State is an immutable accepted PlanState plus full version history, current pending Proposal, used proposal IDs and patient-level reported allergies. Restrictions contain cumulative excluded food and ingredient IDs, exact serving locks, soft preferences, dish cap, meal requirements, dietary mode and allergy policy. The Proposal binds both base and proposed restriction snapshots, base version/state digest, old/new allergy sets, basket digest, optimizer and proposal ID. Its canonical digest is checked at acceptance.

Transition sequence:
1. Build proposed restrictions from the canonical request. Reject dropped cumulative exclusions, locks, preferences, requirements or allergy records, altered dietary mode/policy, and a relaxed dish cap.
2. Solver generates an integer basket using the assigned optimizer. Independent verification checks it against the proposed restrictions. Offering a proposal changes only pending state, not the accepted basket or restrictions.
3. An explicit user acceptance names the pending ID/digest. Verify base version/state, restrictions, allergies, exact quantities, full plan validity and requested meal placement. Commit basket and proposed restrictions in one state transition; clear pending and retire the ID.
4. A failed solver, refusal or unavailable proposal preserves the entire session. A stale acceptance is rejected. Replacing a pending proposal retires its old ID.
5. Allergy reporting immediately persists the patient-level allergy, flags the current plan unsuitable and invalidates pending proposals. Rollback restores the selected historical basket/restrictions while unioning all patient-level allergies and retaining the unsuitable flag; it cannot resurrect pending proposals or recycle IDs.

The independent turn oracle checks expected intent and arguments, actual tool calls, explicit authorization and state. It rejects a numerically valid proposal that does not implement the requested semantic target. A refusal is valid only for a proven infeasible request or out-of-scope medical advice; feasible refusal is invalid and oracle timeout remains unresolved. Unknown allergen records are never treated as proof of safety.

Pure acceptance criteria: corrupted proposal, dropped restriction, wrong ID, no authorization, premature commit, reused ID, allergy loss, incorrect rollback and unauthorized mutation all fail. The production plan-store/chat-service parity test is prepared but skipped until bounded integration authorization.
