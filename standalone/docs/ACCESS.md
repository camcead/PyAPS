# Which branch gets installed (pyaps-standalone)

Changed 2026-11-17 (version 1.1.0): there is **no member/admin level** for PyAPS any more. The tool is for every CAMSPER user and PyAPS is public code.

| You ask for | What happens |
|---|---|
| nothing special, or `--ref camsper` | the stable public version: the branch `camsper` of `github.com/camcead/PyAPS` (see `CAMSPER_BRANCH.md`). The plan has no warning |
| another branch or tag: `main`, `prod`, `dev`, a feature branch, a tag | the tool first checks that the remote has it, then returns a **plan that names it, says what kind it is and warns**: `prod` is what the WEAVE pipeline runs now and `dev` is the next version on trial (operational); `main` is the frozen branch of the PyAPS paper; anything else is unreleased. They can break and are not supported. You install it only with the second, confirmed call |

`pyaps_refs` (or `... cli refs`) lists every branch and the latest tags with those labels.

**What this is and is not.** The GitHub repository `camcead/PyAPS` is public, and so are its `dev` and `prod` branches (checked 2026-11-15 and 2026-11-17 with the unauthenticated GitHub API). Nothing can hide them, so the choice of branch protects no secret; it keeps you on released code unless you decide otherwise, and the warning says so. Anyone who runs `git` by hand can fetch any branch, which the licence allows.
The private operator layer `PyAPS_admin` is **not** handled by this tool at all.

**Old configuration.** An `access` key (`member` or `admin`) in `~/.config/camsper-pyaps-standalone/config.json` from version 1.0.0 is still read, so an old file stays valid, and is ignored. `cli set-access` is accepted and changes nothing. (weavedr-standalone is a different tool: it is private code and keeps its own access level, see its `docs/ACCESS.md`.)
