FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CLINICALWORLD_DATA=/data/episodes
WORKDIR /app
RUN mkdir -p /data && chown 10001:10001 /data
COPY clinicalworld /app/clinicalworld
RUN find /app/clinicalworld -type d -exec chmod 0555 {} + && find /app/clinicalworld -type f -exec chmod 0444 {} +
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=5s --timeout=3s --start-period=3s --retries=5 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=2).close()"]
CMD ["python", "-m", "clinicalworld", "--host", "0.0.0.0"]
