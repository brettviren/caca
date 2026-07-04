# Agent Instructions

## Beads Issue Tracker

This packages uses Beads (`bd` command) for task-based planning and development.  Break down a plan into one or more Beads issues of type "epic" and further into "task" issues with dependencies.


```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd remember "<text>"    # Remember insights for future 
bd prime                # Full summary of commands
```

## Git authority
Agents may run `git commit` for beads/task work in this repo, following standard
commit-message conventions (include the issue ID, e.g.  "Fix auth validation bug
(bd-abc)").

Agents must NOT run `git push`, `bd dolt push`, or any operation that publishes
changes to a remote. Pushing is reserved for the human.


