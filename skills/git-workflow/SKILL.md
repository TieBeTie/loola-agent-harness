---
name: git-workflow
description: Inspect, commit and revert changes with git safely.
---
- See what changed: `git status`, then `git diff` for unstaged and `git diff --cached` for staged.
- Commit one logical change: `git add <files>` then `git commit -m "<imperative summary>"`.
- Undo a file to the last commit: `git checkout -- <file>`; never use `reset --hard` without being asked.
- Find when a line changed: `git log -L <start>,<end>:<file>`.
