"""View the benchmark with official MuJoCo Live, without native Python bindings.

Run: python scripts/view_browser.py --open
Only localhost is served. Official browser assets are cached under results/;
the robot model is loaded locally, without uploading it to an external server.
This is standalone model inspection, not a connection to a running PPO policy.
"""
from __future__ import annotations

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser
import zipfile
import hashlib
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORIGIN = "https://live.mujoco.org"


def model_bundle():
    """Bundle the same nominal XML builder used by the benchmark, plus meshes."""
    from ur7e_bench.model import GRIPPER_DIR, MODEL_DIR, NOMINAL, _build_xml

    output = io.BytesIO()
    root = ET.fromstring(_build_xml(NOMINAL))
    root.find("compiler").set("meshdir", "assets")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("scene.xml", ET.tostring(root, encoding="unicode"))
        for mesh in root.findall("./asset/mesh"):
            filename = mesh.get("file")
            archive.write(MODEL_DIR.parent / filename, "assets/" + filename)
        archive.write(MODEL_DIR / "LICENSE", "LICENSE")
        archive.write(GRIPPER_DIR / "LICENSE", "robotiq_hande/LICENSE")
    return output.getvalue()


class ViewerHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, bundle, cache, **kwargs):
        self.bundle, self.cache = bundle, cache
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/benchmark.mjz":
            self.respond(self.bundle, "application/zip")
            return
        if path == "/health":
            self.respond(b"MuJoCo browser viewer ready", "text/plain")
            return
        # Restrict proxying to the official origin and normal absolute URL paths.
        if not path.startswith("/") or path.startswith("//") or ".." in path or "\\" in path:
            self.send_error(400)
            return
        try:
            url = ORIGIN + path
            key = hashlib.sha256(url.encode()).hexdigest()
            cached = self.cache / key
            mime_file = self.cache / (key + ".mime")
            if cached.exists() and mime_file.exists():
                body, mime = cached.read_bytes(), mime_file.read_text()
            else:
                with urlopen(url, timeout=60) as response:
                    if urlsplit(response.url).hostname != "live.mujoco.org":
                        raise ValueError("unexpected asset redirect")
                    body = response.read()
                    mime = response.headers.get("Content-Type", "application/octet-stream")
                cached.write_bytes(body)
                mime_file.write_text(mime)
            self.respond(body, mime)
        except Exception as exc:
            self.send_error(502, f"Official viewer asset unavailable: {exc}")

    def respond(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the local viewer in your browser")
    parser.add_argument("--export-only", action="store_true", help="write a portable model without starting a server")
    parser.add_argument("--open-existing", action="store_true", help="open an already running local viewer")
    args = parser.parse_args()
    if args.open_existing:
        webbrowser.open(f"http://127.0.0.1:{args.port}/?model=http://127.0.0.1:{args.port}/benchmark.mjz")
        return
    folder = ROOT / "results" / "_tmp_browser_viewer"
    folder.mkdir(parents=True, exist_ok=True)
    bundle = model_bundle()
    artifact = folder / "benchmark.mjz"
    artifact.write_bytes(bundle)
    print(f"Model bundle: {artifact}", flush=True)
    if args.export_only:
        return
    cache = folder / "official_assets"
    cache.mkdir(exist_ok=True)
    handler = partial(ViewerHandler, bundle=bundle, cache=cache)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        base = f"http://127.0.0.1:{server.server_port}"
        url = f"{base}/?model={base}/benchmark.mjz"
        print(f"Viewer: {url}\nCtrl+C stops the server. Model inspection only; Python PPO is separate.", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
