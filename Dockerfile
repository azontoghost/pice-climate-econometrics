# ==============================================================================
# Dockerfile: PICE 2.0 Climate Econometrics Replication Container (Python + R)
# ==============================================================================
FROM rocker/geospatial:4.4.2

LABEL org.opencontainers.image.title="PICE 2.0 Climate Econometrics" \
      org.opencontainers.image.description="Reproducible Python + R environment for Physics-Informed Causal Econometrics"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VENV_PATH=/opt/venv

RUN apt-get update && apt-get install -y --no-install-recommends \
    make \
    python3 \
    python3-pip \
    python3-venv \
    libnetcdf-dev \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv ${VENV_PATH}
ENV PATH="${VENV_PATH}/bin:${PATH}"

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

RUN Rscript -e "options(repos = c(CRAN = 'https://packagemanager.posit.co/cran/__linux__/noble/latest')); \
    install.packages(c( \
        'arrow', \
        'fixest', \
        'dplyr', \
        'geosphere', \
        'yaml' \
    ))"

COPY Makefile /app/Makefile
COPY run_pipeline.py /app/run_pipeline.py
COPY config/ /app/config/
COPY src/ /app/src/
COPY tests/ /app/tests/

RUN mkdir -p /app/data/raw /app/data/interim /app/output/tables /app/output/logs /app/output/figures

CMD ["make", "opensource"]
