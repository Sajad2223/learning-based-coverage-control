FROM python:3.11-slim

# System dependencies: LaTeX for publication figures, libGL for matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    texlive-latex-base \
    texlive-fonts-recommended \
    texlive-latex-extra \
    dvipng \
    cm-super \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies before copying source (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and install in editable mode
COPY . .
RUN pip install --no-cache-dir -e ".[dev,solvers]"

# Create output directories
RUN mkdir -p results/figures results/tables results/logs models data/interim data/processed

CMD ["python", "experiments/run_all.py", "--quick"]
