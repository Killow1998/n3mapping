# N3Mapping maintenance and release

Use GitHub Issues for problem reports. Develop against `dev`; use that branch as the base of maintenance pull requests. The [development guide](development.md) describes existing checks. Keep reproductions, measurements and validation decisions in [evidence](evidence/) with the source revision and relevant environment. Store large recordings outside Git.

1. Reproduce the issue on an identified revision. Record the observable failure, affected ROS adapter, and acceptance case in the issue.
2. Fix it on a branch from `dev` and merge into `dev`. Run the existing checks for the affected entry points. Record the verified commit, result and remaining limitations in the development record.
3. Prepare the release from the current `main`. Merge the verified `dev` commit with `git merge --no-ff --no-commit <verified-dev-sha>`. Resolve maintenance-only paths by removing `maintenance/` from the release tree. Keep the operating guides in `docs/`.
4. Compare the staged release against the verified commit with `git diff --cached <verified-dev-sha> -- . ':(exclude)maintenance/**'`. This must be empty. Inspect `git ls-files maintenance docs` to confirm the published documentation. Check relative links and both ROS build/test jobs, including their existing native map-extension E2E.
5. Publish the release commit to `main` and link the commit and CI result to the issue. Close it when its acceptance case passes. Continue maintenance on `dev`; the release merge records the verified development commit as a parent.
