FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY exporter/ exporter/
COPY model/ model/
COPY serving/ serving/
COPY ingestion/ ingestion/

# Create directories the app may write to
RUN mkdir -p logs data

# Expose the serving port
EXPOSE 8000

# Run the FastAPI app with uvicorn
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
