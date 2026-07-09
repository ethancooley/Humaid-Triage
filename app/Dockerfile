FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY static ./static

# model_files/ is NOT copied here — see README for the two supported
# ways to provide the trained model (bundle locally or load from HF Hub)
COPY model_files ./model_files

ENV MODEL_SOURCE=local
ENV MODEL_PATH=./model_files
ENV TEMPERATURE=1.115

# Render injects PORT at runtime (default 10000); fall back to 7860
# locally if PORT isn't set. Shell form (not exec form) is required for
# the ${PORT} environment variable substitution to work.
EXPOSE 7860
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}
