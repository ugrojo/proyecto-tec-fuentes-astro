# TODO: Is this just used for testing?
# Native (multi-arch) image for the pure-Python steps (spread_model.py, plot_detections.py, combined.py),
# so they don't run under amd64 emulation like the SourceXtractor++ image.
FROM python:3.12-slim
# scikit-learn pinned: the models trained here (combined.py train) are loaded in pipeline.Dockerfile's image,
# and pickled models don't load reliably across versions. Change both together.
RUN pip install --no-cache-dir "numpy<2.4" astropy matplotlib scikit-learn==1.9.1
