# The `camsper` branch of github.com/camcead/PyAPS

`camsper` is the branch that the tool installs by default, for every CAMSPER user: **the latest prod commit that has proved itself**.

| Branch | What it is |
|---|---|
| `main` | frozen until the PyAPS paper is approved; the version the paper describes. Not touched. |
| `dev` | the next release on trial. Operational branch. |
| `prod` | what the WEAVE pipeline runs now. Operational branch. |
| `camsper` | the stable public version for CAMSPER users: a prod commit promoted by hand (below), plus the folder `standalone/` that holds this tool |

All of them are public on GitHub. What keeps unfinished work out of `camsper` is the promotion rule, not secrecy.

## Promotion rule (dev, then prod, then camsper)

A prod commit is promoted to `camsper` only when **all three** hold:
1. it is the commit the Imperial pod is running now (read its head with the version-coherence check or `pod_code_state`);
2. the test suite gives the same result as the last known-good run of prod;
3. the owner says "promote".

Nobody commits to `camsper` directly, except the folder `standalone/` (this tool). The move is `tools/promote_camsper.sh` of the weave-standalone repository: dry run by default; it needs `--pod-head <sha>` (the head read from the pod) and refuses if that is not the commit being promoted. It merges the prod commit into `camsper`, so `standalone/` stays.

No GitHub *release* is made from `camsper` (only the branch), so the Zenodo record of the paper is not triggered.
