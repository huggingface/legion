# The Legion run viewer: Harbor's own viewer, read-only, over private `legion export` datasets.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
# Legion pins harbor 0.25.0 (pyproject.toml): the trials it exports are that version's models
RUN pip install --no-cache-dir "harbor==0.25.0" "huggingface_hub>=1.0,<3" "uvicorn>=0.38,<1"
USER user
ENV HOME=/home/user LEGION_VIEWER_DIR=/home/user/data PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
WORKDIR /home/user/app
COPY --chown=user app.py .
EXPOSE 7860
CMD ["python", "app.py"]
