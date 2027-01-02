# The campaign on the processor, on any computer with Docker: tests, then the tiny campaign.
#   docker build -t deepracer-campaign . && docker run --rm deepracer-campaign
# The tiny campaign needs a few pictures in data/: see experiments/campaign_ways/small_pictures.py.
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /campaign
COPY pyproject.toml uv.lock ./
# All versions are those of uv.lock. Only torch is its smaller build without the card's libraries.
RUN uv export --quiet --frozen --no-hashes --no-emit-project --no-default-groups \
        --extra hpo --extra perception --extra dev --prune torch \
        --output-file locked.txt \
    && version=$(grep --after-context=1 '^name = "torch"$' uv.lock | grep --only-matching '[0-9.]*[0-9]') \
    && uv pip install --system --no-cache --torch-backend cpu --requirement locked.txt "torch==$version"

# What the simulator and its pictures load from the system.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git libegl1 libgl1 libgl1-mesa-dri \
        libglib2.0-0 libx11-6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY . .
RUN cp experiments/places_example.py experiments/places.py \
    && cp experiments/campaign_ways/database_example.py experiments/campaign_ways/database.py
ENV PYTHONPATH=/campaign OMP_NUM_THREADS=2 WANDB_MODE=disabled
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "--durations=5", "tests/test_campaign_places.py", \
     "tests/test_campaign_pilot_description.py", \
     "tests/test_campaign_ways.py", "tests/test_campaign_ways_cars.py", \
     "tests/test_campaign_ways_end.py", \
     "tests/test_campaign_ways_process.py", "tests/test_campaign_services.py", \
     "tests/test_campaign_ways_end_tiny.py"]
