---
trigger: always_on
description: Keep the project README in sync with completed features.
---

# README maintenance

Before declaring a feature complete, inspect the repository-root `README.md`
against the behavior that actually shipped. Update it in the same change to
cover the feature's user-visible behavior, API or UI entry point, setup and
defaults, execution flow, and material limitations. Update affected diagrams
and links as well. If the feature changes the backend playground, also update
`web/README.md`; keep linked detailed guides consistent.

Describe implemented behavior only. Distinguish the checked-in configuration
from code fallback defaults, and label experiments as experiments. Verify new
commands and local links. If the README already covers the feature accurately,
say that it was checked when reporting completion.
