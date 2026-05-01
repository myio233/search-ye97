# Search Ye97

Search Ye97 is a FastAPI and static frontend app for searching exam-paper questions by text or uploaded image/PDF. It builds a local SQLite index from a papers directory, runs OCR for uploaded files, and returns matching question records with preview and PDF links.

## Features

- Text search over indexed question content.
- Image/PDF upload search through OCR.
- Optional semantic and image-vector search.
- Login and email-verification flow for controlled access.
- Deployment templates for Nginx and systemd.

## Project Structure

```text
backend/     FastAPI app, index builders, OCR/search services
frontend/    Static HTML/CSS/JS client
scripts/     Local setup, start, stop, restart, and index scripts
deploy/      Example Nginx and systemd deployment files
storage/     Runtime data directory, intentionally empty in Git
```

## Requirements

- Python 3.11 or newer
- A local directory containing the paper PDFs/images to index
- SMTP credentials if email verification is enabled
- Volcengine OCR credentials if remote OCR is used

## Setup

```bash
scripts/bootstrap.sh
cp backend/.env.example backend/.env
```

Edit `backend/.env` before starting the server:

- `PAPERS_ROOT` must point to your local papers directory.
- `AUTH_SECRET` should be a long random string.
- `AUTH_PASSWORD` is required for password login.
- `SMTP_*` is required for email verification.
- `VOLCENGINE_OCR_*` is required if `UPLOAD_OCR_PROVIDER` uses Volcengine.

Build the local index:

```bash
scripts/rebuild_index.sh
```

Start the app:

```bash
scripts/start_server.sh
```

The backend serves the frontend and API on `http://127.0.0.1:8093` by default.

## API

- `GET /api/health`
- `GET /api/search/text?q=...`
- `POST /api/search/image`
- `POST /api/index`
- `POST /api/auth/login`
- `POST /api/auth/register`

## Runtime Data

The repository does not include indexed databases, uploaded files, OCR caches, preview images, or logs. These files are generated under `storage/` at runtime and are ignored by Git.

## Deployment

`deploy/nginx.example.conf` and `deploy/search-ye97.service` are templates. Replace `search.example.com`, `/opt/search-ye97`, the Linux user, and certificate paths with values for your server before installing them.

## Notes

Search quality depends on the source paper structure and OCR quality. Poorly structured PDFs may need cleanup before indexing for best results.
