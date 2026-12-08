# kjfd-face-worker
Code only. Finds and matches faces for the KJFD media app (app.kjfd.org). Runs on GitHub Actions every 15 minutes and in a longer pass Friday 10 PM New York. No photos or data live here. The app token is an Actions secret (`FACE_WORKER_TOKEN`). The app applies decisions only when an admin turns automatic naming on, logs every one, and can undo them.
