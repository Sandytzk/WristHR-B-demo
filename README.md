# WristHR_B online demo

BME6145 project by TIAN Zhenkun. A neural network assesses wrist PPG heart-rate reliability, and fixed fuzzy rules add evidence from wrist acceleration. ECG-derived reference heart rate provides training labels and evaluation.

The interactive app supports five held-out participant folds, two selected examples, 64,697 test windows, model inference, five-fold comparisons and PNG/PDF/CSV exports. It uses the saved `runs/retrain_20261129` models.

See [DEPLOY.md](DEPLOY.md) for deployment and local startup, and [DATA.md](DATA.md) for dataset attribution, processing and the CC BY 4.0 license. The deployment package retains the compact source recordings and reference values used by the report.
