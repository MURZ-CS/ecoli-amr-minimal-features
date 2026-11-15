# Docker Usage Guide

This project is built to run inside Docker primarily for Jupyter-based analysis, not to execute the whole pipeline automatically on startup.

## What the container does

The image in [Dockerfile](Dockerfile) does the following:

- installs Python 3.11
- installs dependencies from [requirements.txt](requirements.txt)
- copies the repo into `/app`
- exposes port `8888`
- starts JupyterLab on startup

It does not run every project script automatically. In other words, the container does not execute files like `phase_a_label_cleaning.py`, `phase_b_linking_and_selection.py`, or `phase_d1_maf_filter.py` just by starting the container.

The usual workflow is:

1. start JupyterLab in the container
2. open notebooks or run scripts inside the container
3. use the mounted repo folder to edit files locally or in the container

---

## Prerequisites

Make sure Docker Desktop or Docker Engine is installed and running.

---

## Option 1: Use Docker Compose (recommended)

From the project root:

```bash
docker compose up --build
```

Then open:

```text
http://localhost:8888/lab
```

The compose file in [compose.yml](compose.yml) mounts the project into `/app` and exposes port 8888.

To stop it:

```bash
docker compose down
```

---

## Option 2: Build and run directly with Docker

Build the image:

```bash
docker build -t ecoli-amr .
```

Run the container:

```bash
docker run --rm -it -p 8888:8888 -v "${PWD}:/app" ecoli-amr
```

Then visit:

```text
http://localhost:8888/lab
```

---

## Run scripts inside the container

If you want to run a Python script such as `phase_a_label_cleaning.py` or `phase_c_feature_matrix.py`, start a shell inside the running container:

```bash
docker compose exec ecoli-amr bash
```

Then run:

```bash
python phase_a_label_cleaning.py
```

Or, if the container is not already running:

```bash
docker run --rm -it --entrypoint /bin/bash -v "${PWD}:/app" ecoli-amr
```

Then execute the script from inside the container.

---

## Useful commands

Check running containers:

```bash
docker ps
```

View logs:

```bash
docker compose logs -f
```

Rebuild without cache:

```bash
docker compose up --build --force-recreate
```

Remove old containers/images:

```bash
docker system prune -a
```

---

## Notes

- The container is designed for development and experimentation.
- The project data and outputs are stored in the mounted workspace, so changes are visible in the repo on your host machine.
- The image is not meant to be a production deployment or a batch pipeline runner.
- Because Jupyter token/password is disabled in the command, the notebook can be opened without login at `localhost:8888`.

---

## Example workflow

```bash
docker compose up --build
# open browser at http://localhost:8888/lab
# run notebooks or use Python scripts inside the container
# when finished:
docker compose down
```
