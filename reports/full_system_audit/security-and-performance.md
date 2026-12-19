# Local serving, privacy and performance

## Reviewed endpoints

| Route | Behavior exercised |
| --- | --- |
| GET `/`, `/styles.css`, `/app.js`, `/favicon.png` | Fixed local allowlist. Valid content is served and an unknown route returns 404. |
| GET `/health` | Reports device, model manifest count and research-only state. It does not preload models or attest to the accuracy of predictions. |
| POST `/analyze` | JSON request only. Valid scope-skipped runs return 200, invalid images or views return 400, concurrent analysis returns 503, foreign origin is rejected and non-JSON receives 415. |

The application binds to `127.0.0.1` and checks Host and Origin. Responses use no-store and a content security policy that limits loads to local assets and the image data used by the workbench. The application does not persist submitted images or print access logs. It holds inputs, masks and thumbnails in process and browser memory while processing and reviewing the case. An explicit download writes PNG or JSON locally. JSON export preserves masks and stage metadata and omits radiograph pixels and stage thumbnails. Synthetic-only browser artifacts are checked in with this audit. Real data and per-case identifying metadata are excluded.

Limits include a 36 MiB request body, 12 MiB per image, 20 megapixels per decoded image, a 20 megapixel FleXray square and one active analysis. Loading verified weights on demand avoids keeping every torch model resident on the 4 GB GPU. Safetensors are checked against the local manifest before model load. The CPU ONNX session is cached for later requests. A 503 asks for a later retry rather than allocating another case behind the running request.

The service remains a local research application. It has no user authentication, request queue, telemetry, or remote deployment controls. The CLI and HTTP paths are tested with the installed Pillow/pydicom/ONNX stack. This audit checked behavior against local fixtures and did not establish the absence of vulnerabilities in transitive dependencies.

## Performance protocol

See [measurements](measurements.json) for the tested device, driver, timed samples and resource usage. The benchmark runs the actual frozen wrist and V4 forward passes using synthetic 384 × 512 and 320 × 480 images, with actual thumbnail and PNG serialization. The measured scope includes model load, image decode, forward passes, restoration and serialization, and excludes HTTP transport and browser work. CUDA synchronization brackets each timing. Peak allocated and reserved memory are PyTorch allocator metrics. Windows working set is process-wide and includes libraries and, when exercised, the optional ONNX CPU session. The driver snapshot reflects the whole GPU. These are local diagnostic measurements, with first and subsequent runs retained, rather than a throughput or tail-latency benchmark.

| Workload | Measured elapsed time | CUDA peak allocated / reserved | Process peak working set after workload |
| --- | --- | --- | --- |
| One wrist view + V4 | 5.26 s first, 0.70 s and 0.67 s subsequent | 179.59 / 240 MiB | 1,280.89 MiB |
| Two wrist views + V4 | 1.33–1.50 s across three runs | 179.59 / 240 MiB | 1,290.49 MiB |
| One wrist view + V4 + FleXray | 2.75 s first ONNX run, 1.66 s subsequent | 179.59 / 240 MiB | 2,009.79 MiB |
