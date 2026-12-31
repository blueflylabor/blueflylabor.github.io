"""Serve the standalone German lab on localhost."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=4173)
args = parser.parse_args()
os.chdir(Path(__file__).resolve().parent)

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
        ".js": "text/javascript",
    }

with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
    print(f"德语语音练习室 http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
