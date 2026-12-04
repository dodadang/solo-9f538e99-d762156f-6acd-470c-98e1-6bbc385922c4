FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 5000

# 工作区总字节上限可用环境变量 WS_TOTAL_BYTES 覆盖
CMD ["flask", "--app", "app.server", "run", "--host", "0.0.0.0", "--port", "5000"]
