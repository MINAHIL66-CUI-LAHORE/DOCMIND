FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY .streamlit ./.streamlit
COPY samples ./samples
COPY run.py ./

RUN mkdir -p /app/data
EXPOSE 8000 8501

# Starts the API and the interface together.
CMD ["python", "run.py", "--host", "0.0.0.0"]
