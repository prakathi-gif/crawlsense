FROM python:3.13-slim
WORKDIR /app
COPY requirements-run.txt .
RUN pip install --no-cache-dir -r requirements-run.txt
COPY crawlsense crawlsense
COPY models models
COPY results results
COPY data/sample_recording.csv data/
COPY web web
RUN python -m crawlsense.server
RUN useradd -m app
USER app
ENV CRAWLSENSE_PUBLIC=1 PORT=7860 NUMBA_CACHE_DIR=/tmp MPLCONFIGDIR=/tmp
EXPOSE 7860
CMD ["sh", "-c", "exec waitress-serve --host=0.0.0.0 --port=$PORT --threads=8 crawlsense.server:app"]
