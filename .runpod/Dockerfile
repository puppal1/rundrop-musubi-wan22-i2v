# created: 2026-12-06T09:30:00-08:00
# updated: 2026-12-06T09:30:00-08:00
# Hub smoke image — ping handler only. Full train Pod uses boot.sh on pytorch base.
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --root-user-action ignore runpod

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
