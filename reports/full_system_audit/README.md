# FractureIQ full system audit

**Verdict: ready for a supervised B.Tech research demonstration with synthetic fixtures or authorized research radiographs.** The local workflow and frozen-model integration passed the checks below. The missing original case and the lack of genuinely independent segmentation validation limit the claims an examiner should draw from the images.

| Evidence | Contents |
| --- | --- |
| [Issue register](issues.md) | Severity, root cause, fixes, tests and open limitations |
| [Visual audit](visual-audit.md) | CardioTwin comparison and desktop, tablet, mobile, and trace screenshots |
| [Model and alignment audit](model-audit.md) | Frozen evidence, leakage checks, false positives and negatives, and the search for the original case |
| [Local serving and performance](security-and-performance.md) | API behavior, privacy, admission, dependency limits, and measurement method |
| [Measurements](measurements.json) | Actual GPU latency and allocator peaks, Windows working set, development geometry comparison, and HTTP results |
| [Architecture, demonstration and viva](architecture-and-viva.md) | Examiner walkthrough, model data flow, and expected viva answers |

## Verification record

- [Contract tests](contract-tests.log) and [optimized Python tests](optimized-contract-tests.log) cover original contracts and new input and trace regressions.
- [GPU smoke log](release-smoke.log) and [receipt](release-smoke.json) contain all nine checks, including the 37-case development parity run. The pre-existing receipt and baseline metrics retain their Git content.
- [Chrome evidence](browser-tests.log) and [browser checks](browser-regression.js) cover the viewer, inference options, trace, downloads and responsive layouts.
- [System assertions and measurements](system-tests.log) are produced by [verify-system.py](verify-system.py). [Checkpoint provenance](source-checkpoints.log) confirms the selected original archive members. [Original image search](greenstick-search.log) records the ZIP catalog search.
- [Archived V4 metric recomputation](archived-metrics.json) was generated with [recompute-archived-metrics.py](recompute-archived-metrics.py) on the existing development prediction archive.

To reproduce the system probe, start the loopback app with the existing environment. From the repository root set `PYTHONPATH` to the repository root, then run `verify-system.py` with `--research` pointing to the existing private research directory and `--output` pointing to a new report path. The test uses local synthetic inputs and existing authorized development data, without writing patient-level results.

For Chrome, start an isolated Playwright CLI session on the running app with a working directory containing the three synthetic fixtures and a writable `full-audit/screenshots` subdirectory. Run `playwright-cli run-code --filename browser-regression.js` in that session. The before screenshots were captured using `capture-before.js` on the preserved Workbench baseline before audit edits.
