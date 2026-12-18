FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml .
COPY core core
COPY variants variants
COPY data data
COPY evals evals
RUN pip install --no-cache-dir -e ".[stores,docs,redis]"
RUN python data/synthetic/generate.py

ENV MODEL_PRESET=fake
ENV RAG_STORE=memory
CMD ["uvicorn", "variants.t52_recursive_summary.main:app", "--host", "0.0.0.0", "--port", "8052"]
