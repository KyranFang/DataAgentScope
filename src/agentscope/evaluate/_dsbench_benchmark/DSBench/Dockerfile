FROM python:3.9

WORKDIR /workspace

# Install system dependencies if needed (e.g., for some python packages)
RUN apt-get update && apt-get install -y \
    build-essential \
    libpq-dev \
    libssl-dev \
    libffi-dev \
    libxml2-dev \
    libxslt1-dev \
    zlib1g-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
# Note: Ensure requirments.txt is in the build context
RUN pip install --upgrade pip

# Install Python dependencies
RUN pip install google-cloud-bigquery db-dtypes pandas matplotlib scikit-learn seaborn numpy scipy statsmodels xgboost plotly tabulate snowflake-connector-python duckdb openpyxl openai tiktoken

# Set default command (optional)
CMD ["/bin/bash"]
