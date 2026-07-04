# Agent Instructions

## Beads Issue Tracker

This packages uses Beads (`bd` command) for task-based planning and development.  Break down a plan into one or more Beads issues of type "epic" and further into "task" issues with dependencies.


```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd remember "<text>"    # Remember insights for future 
bd prime                # Print full summary of command
```

