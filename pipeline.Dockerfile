# The folder pipeline (pipeline.py, classification only) in one image. SourceXtractor++, SExtractor, PSFEx and
# the Python steps are all installed here and run as local processes (NO_DOCKER=1), so no Docker socket is
# needed; the pipeline folder is the /data volume. From the repository root:
#   docker build -f pipeline.Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t stargal-pipeline .
#   mkdir -p pipeline/models/SuprimeCam && cp output/cnn/combined.pkl pipeline/models/SuprimeCam/
#   docker run -d --name stargal-pipeline --stop-timeout 60 --user "$(id -u):$(id -g)" -v "$PWD/pipeline:/data" \
#     -p 127.0.0.1:8023:8023 stargal-pipeline
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/pipeline:/data" stargal-pipeline status  # or run, retry STEP
# The first run is the watcher (default command); drop uploads into pipeline/inbox/ and follow them on the status
# page, http://localhost:8023/ (-p 127.0.0.1:... keeps it to this computer). --user keeps the files in
# the volume owned by you. `docker stop stargal-pipeline` interrupts the running steps; they resume on the next
# start. pipeline.py gives them 8 s to stop; --stop-timeout 60 lets an item it is handing on finish moving.
# astrorama only publishes linux-64 builds, so arm64 hosts run this under emulation.
FROM --platform=linux/amd64 mambaorg/micromamba:2.0
# Tool versions as in conda_sourcextractor_1_1_0.Dockerfile (numpy<2.4: astropy 6.1 still uses np.in1d).
# scikit-learn must match python_tools.Dockerfile, where the models are trained: pickled models don't load
# reliably across versions. tini passes `docker stop` on to pipeline.py and reaps finished processes.
RUN micromamba install -y -n base -c astrorama -c conda-forge sourcextractor=1.1.0 "numpy<2.4" matplotlib-base \
        astromatic-source-extractor=2.28 astromatic-psfex=3.24 scikit-learn=1.9.1 tini \
    && micromamba clean --all --yes
ARG MAMBA_DOCKERFILE_ACTIVATE=1
WORKDIR /app
# Only what classification needs (no training or CNN code).
COPY pipeline.py pipeline_web.py pipeline_web.html pipeline_help.html pipeline_guide.html pipeline_sources.py \
     pipeline_cutout.py images.py spread_model.py class_star.py mu_max.py combined.py assemble.py \
     run_sourcextractor.sh ./
COPY config/ config/
COPY pipeline_guide/ pipeline_guide/
RUN sourcextractor++ --help > /dev/null && source-extractor -v && psfex -v \
    && python -c "import pipeline, pipeline_web, pipeline_sources, pipeline_cutout, combined, assemble, sklearn"
ARG GIT_COMMIT=unknown
# The status page listens on every interface of the container; publish it on the host's loopback only.
ENV NO_DOCKER=1 PIPELINE_ROOT=/data PIPELINE_WEB=0.0.0.0:8023 GIT_COMMIT=$GIT_COMMIT MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONDONTWRITEBYTECODE=1
VOLUME /data
EXPOSE 8023
ENTRYPOINT ["/opt/conda/bin/tini", "--", "/usr/local/bin/_entrypoint.sh", "python", "/app/pipeline.py"]
CMD ["watch"]
