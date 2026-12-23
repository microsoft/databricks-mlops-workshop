# Workflows

GitHub Actions pipelines for the workshop. **CD is a non-executable example in this public repo**; neither automatic nor manual deployments are enabled.

| File | Description |
|---|---|
| [ci.yml](ci.yml) | Checks `src/` matches generated `solution/` output and runs card-ingestion and notebook SQL-safety regression tests on PRs and pushes to `main`. Linting is disabled; PR bundle validation is not configured. |
| [cd.yml.example](cd.yml.example) | Non-executable deployment example with manual dispatch and commented triggers for dev (`dev`), staging (`main`), and prod (`release/**` or `vX.Y.Z` tags). |

For real deployments, configure per-environment service principals, OIDC, GitHub Environments with deployment branch/tag restrictions, and a production reviewer; restore lint/PR validation and branch protection, then rename `cd.yml.example` to `cd.yml` and enable its push/tag triggers. See the [CI/CD setup](../../README.md#cicd-promoting-the-bundle-across-environments) for exact settings.
