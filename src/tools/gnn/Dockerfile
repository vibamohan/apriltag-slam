FROM python:3.12-slim
WORKDIR /workspace
COPY src/tools/gnn/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu && \
    pip install --no-cache-dir -r /tmp/requirements.txt
ENTRYPOINT ["python"]
