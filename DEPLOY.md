# Online demonstration

The cloud application uses the same interface, five saved models and test windows as the local demo. It runs inference from `runs/retrain_20261129`; it does not retrain models.

## Live service

- Demo: https://wristhr-b-demo.onrender.com
- Dashboard: https://dashboard.render.com/web/srv-dcaeei0jo6nc73b3aar0
- Source: https://github.com/Sandytzk/WristHR-B-demo (`main`, private)
- Deployed commit: `3cb1c487224b14f0182785fd1b1a0b049753227c`

The service uses the Free plan in Singapore. Pushes to the repository's `main` branch automatically deploy. Local file changes take effect online only after they are included in that repository.

## Render configuration

- Runtime: Python 3.11 (selected by `.python-version`)
- Build: `pip install -r requirements-cloud.txt`
- Start: `gunicorn cloud_app:app --bind 0.0.0.0:$PORT --workers 1 --threads 1 --timeout 120 --access-logfile - --error-logfile -`
- Health check: `/healthz`
- Plan: Free
- Region: Singapore
- Saved run: `WRISTHR_RUN=runs/retrain_20261129`
- Export directory: `WRISTHR_EXPORT_DIR=/tmp/wristhr-exports`

`render.yaml` contains these settings. Use one worker to avoid duplicating the data in memory. The application also serializes model analysis and plotting to protect Matplotlib's shared state. The dependencies are pinned to the verified model environment.

The Free service sleeps after 15 minutes without traffic. Opening the link wakes it; allow about a minute before a demonstration. Exported files are temporary: they are retained for up to one hour, subject to a limit of 64 export folders and 64 MiB, and are removed when the host restarts. Download figures and data you want to keep. Models and source data are deployed with the application and remain available after a restart.

## Deployment package

Run `./WristHR_B/bin/python scripts/package_cloud_demo.py` to assemble `output/deploy/WristHR-B-demo/` and a ZIP beside it. The package includes the application, model artifacts, prepared window table, compact recordings, saved predictions, source attribution and deployment settings. It excludes virtual environments, older runs, presentation drafts, temporary files and previous exports.

The GitHub repository is private. The running web service is intended to be publicly accessible through its HTTPS URL. Render must be authorized to read the repository.

## Local cloud-runtime check

```bash
./WristHR_B/bin/python -m pip install -r requirements-cloud.txt
WRISTHR_RUN=runs/retrain_20261129 \
WRISTHR_EXPORT_DIR=/tmp/wristhr-cloud-check \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
./WristHR_B/bin/gunicorn cloud_app:app \
  --bind 127.0.0.1:8877 --workers 1 --threads 1 --timeout 120
```

Open `http://127.0.0.1:8877/`. The original `demo_app.py` command remains available for the local presentation workflow.

Hosting references: [Render web services](https://render.com/docs/web-services), [Free service limits](https://render.com/docs/free).
