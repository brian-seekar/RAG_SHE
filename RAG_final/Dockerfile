FROM python:3.11-slim

WORKDIR /app

# Copy requirements first for better Docker layer caching
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy all files
COPY . .

# Add the current directory to Python path so 'app' module can be found
ENV PYTHONPATH=/app

# Create __init__.py if it doesn't exist
RUN touch app/__init__.py

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]