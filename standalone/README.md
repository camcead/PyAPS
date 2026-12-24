# pyaps-standalone

Install and use **PyAPS** (the WEAVE Advanced Processing System) on your own machine through Claude, with a local MCP server. Public code: it carries no secret and installs only public PyAPS.

* The default is the branch **`camsper`** of `github.com/camcead/PyAPS`: the latest prod commit that is running and has passed its tests (`docs/CAMSPER_BRANCH.md`). Anyone may use this tool; no project and no account are needed.
* Any other branch or tag (`prod`, `dev`, `main`, ...) can be installed after a plan that names it and warns that it is not the stable version, see `docs/ACCESS.md`.
* Licence: MIT (`LICENSE`); the third-party packages it installs keep their own licences and are installed by your own pip, never bundled (`NOTICE`).
* Every install is a plan first and a second confirmed call; long steps run as background jobs.

This folder is `standalone/` on the `camsper` branch. Install: `docs/INSTALL.md`. Tests: `python -m pytest tests`.
