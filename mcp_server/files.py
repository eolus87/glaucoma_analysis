"""The route that serves artifact files: GET /artifacts/{id}/{filename}."""
# Standard libraries
from datetime import datetime

# Third party libraries
from starlette.responses import FileResponse, PlainTextResponse
from starlette.routing import Route

# Custom libraries
from artifacts import DEFAULT_RETENTION, resolve

MEDIA_TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".csv": "text/csv; charset=utf-8",
               ".json": "application/json"}

# The report and the gallery are self-contained pages: they need their own inline script and
# style and nothing from the network, so the browser is told to allow exactly that.
HTML_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
               "img-src 'self' data: blob:; font-src data:")


def artifact_route(artifacts_dir, retention=DEFAULT_RETENTION, now=datetime.now):
    """Return the Starlette route serving the files of `artifacts_dir`.

    An unknown id, an expired artifact, an unlisted file and a malformed name all give the same
    404, so the answer reveals nothing about which ids exist.
    """
    async def serve(request):
        path = resolve(artifacts_dir, request.path_params["artifact_id"], request.path_params["filename"], retention, now)
        if path is None:
            return PlainTextResponse("Not Found", status_code=404)
        headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=3600"}
        if path.suffix == ".html":
            headers["Content-Security-Policy"] = HTML_POLICY
        return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"), headers=headers)

    return Route("/artifacts/{artifact_id}/{filename}", serve, methods=["GET"])
