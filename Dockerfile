# IsyaratAI public demo (Hugging Face Docker Space). CPU only.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 GLOG_minloglevel=2
WORKDIR /home/user/app
COPY --chown=user requirements-space.txt .
RUN pip install --no-cache-dir --user torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements-space.txt
COPY --chown=user . .
# Fail the build if any pinned artifact or source hash differs (same checks as at runtime).
RUN python -m tools.verify_space
EXPOSE 7860
CMD ["python", "-m", "backend.app.space", "--allow-public"]
