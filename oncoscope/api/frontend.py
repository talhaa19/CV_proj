"""Serves the built React frontend (frontend/dist) from the API process.

Used by the portable offline demo: page and API share one origin, so the
frontend's default API base "/api/v1" reaches this backend with no proxy, no
CORS and no internet connection. Off unless ONCOSCOPE_FRONTEND_DIST names a
build directory, so the API-only deployment (Vercel frontend calling the
backend through a tunnel) behaves exactly as before.
"""
from __future__ import annotations

import os
from pathlib import Path

from starlette.responses import FileResponse

# Python's mimetypes module reads the Windows registry, which on some machines
# maps .js to text/plain (browsers then refuse to run the module scripts) and
# on this project's own machine knows no type for .woff2, .glb or .webp.
MEDIA_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".wasm": "application/wasm",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}


def frontend_dist() -> Path | None:
    """The build directory to serve, or None when serving is off or the
    directory holds no index.html. Read on every call, like the storage
    settings, so tests can switch it with monkeypatch.setenv."""
    value = os.environ.get("ONCOSCOPE_FRONTEND_DIST")
    if not value:
        return None
    dist = Path(value)
    return dist if (dist / "index.html").is_file() else None


def is_api_path(path: str) -> bool:
    return path == "/api" or path.startswith("/api/")


def frontend_response(dist: Path, url_path: str) -> FileResponse | None:
    """What a GET for url_path returns, or None for a 404.

    A file under dist is served as it is. A path whose last segment has no
    file extension is a client-side route (/workspace/viewer/<id>) and gets
    index.html. A missing file with an extension stays a 404, so a stale
    script URL fails visibly instead of receiving HTML. Anything that
    resolves outside dist (.., a drive letter, a link) is refused."""
    root = dist.resolve()
    relative = url_path.lstrip("/")
    if relative:
        candidate = (root / relative).resolve()
        if candidate != root:
            if root not in candidate.parents:
                return None
            if candidate.is_file():
                return _file(candidate, immutable=candidate.parent == root / "assets")
            if "." in candidate.name:
                return None
    return _file(root / "index.html", immutable=False)


def _file(path: Path, immutable: bool) -> FileResponse:
    # Vite puts a content hash in every name under assets/, so those can be
    # cached forever; index.html and the public files keep their names
    # between builds and must be revalidated.
    cache = "public, max-age=31536000, immutable" if immutable else "no-cache"
    media_type = MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": cache})
