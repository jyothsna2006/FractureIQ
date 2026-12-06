# Git upload checklist

- Source and nine selected inference-only weight files; preserve original research directory and private split receipts.
- Review code ownership and dataset/weight terms before making the repository public. No blanket license is assumed.
- Confirm intended GitHub account, repository name and visibility before creating a remote or pushing.
- Prefer a private repository while the coursework and dataset search are in progress.
- New local browser application implemented; model and HTTP smoke tests passed. Browser interaction tests and review remain before release.
- Never store credentials, raw medical files or patient manifests in Git. Only stage the nine selected inference weights via LFS. Check redistribution rights before pushing any weight; keep third-party external weights ignored.
- Final comparative results are fixed research evidence, not a clinical claim.
