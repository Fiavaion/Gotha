# ADR-0001: The project is named Gotha

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** Project owner

## Context

The requirements document fixed the project's name as Macalla in binding decision D14.
On the same day the owner chose Gotha as the final name and created the public repository
under it. The name is hard to reverse once code exists: it becomes the Python package
name, the repository name, the Unreal plugin name, the installer name and the default
Live Link subject prefix.

## Decision

The project is named **Gotha**. This supersedes the name in D14. The rest of D14 stands:
the project is a public open-source release.

- Python package and command-line entry point: `gotha`
- Repository: `Fiavaion/Gotha`
- Every new file, identifier and user-facing string uses Gotha.

## Consequences

- ✅ One name from the first commit, so no rename migration in code.
- ❌ Requirements and research documents written before the decision still say Macalla
  in their titles and body text. Only D14 was updated. Read "Macalla" in those documents
  as Gotha.

## Alternatives considered

1. Keep Macalla — rejected by the owner.
2. Use Macalla until the working folder is renamed, then switch — rejected because it
   would put the old name into package and repository identifiers that are costly to
   change later.
