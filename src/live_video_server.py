"""Local MJPEG server for continuously displaying annotated simulation frames."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread


VIDEO_HOST = "127.0.0.1"
VIDEO_PORT = 8766


class LiveFrameStore:
    def __init__(self):
        self._condition = Condition()
        self._jpeg = None
        self._sequence = 0

    def publish(self, jpeg_bytes):
        with self._condition:
            self._jpeg = jpeg_bytes
            self._sequence += 1
            self._condition.notify_all()

    def next_frame(self, previous_sequence, timeout=1.0):
        with self._condition:
            if self._sequence <= previous_sequence:
                self._condition.wait(timeout)
            if self._sequence <= previous_sequence:
                return previous_sequence, None
            return self._sequence, self._jpeg


class LiveVideoServer:
    def __init__(self):
        self.frames = LiveFrameStore()

        class RequestHandler(BaseHTTPRequestHandler):
            def do_GET(handler_self):
                if handler_self.path == "/":
                    page = (
                        "<!doctype html><html><head><meta name='viewport' "
                        "content='width=device-width,initial-scale=1'>"
                        "<style>html,body{margin:0;background:#080716;overflow:hidden}"
                        "img{display:block;width:100%;height:auto;object-fit:contain}</style>"
                        "</head><body><img src='/video_feed' alt='Live annotated traffic'></body></html>"
                    ).encode("utf-8")
                    handler_self.send_response(200)
                    handler_self.send_header("Content-Type", "text/html; charset=utf-8")
                    handler_self.send_header("Content-Length", str(len(page)))
                    handler_self.send_header("Cache-Control", "no-store")
                    handler_self.end_headers()
                    handler_self.wfile.write(page)
                    return

                if handler_self.path != "/video_feed":
                    handler_self.send_error(404)
                    return

                handler_self.send_response(200)
                handler_self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                handler_self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                handler_self.send_header("Pragma", "no-cache")
                handler_self.end_headers()
                sequence = 0
                try:
                    while True:
                        sequence, jpeg_bytes = self.frames.next_frame(sequence)
                        if jpeg_bytes is None:
                            continue
                        handler_self.wfile.write(b"--frame\r\n")
                        handler_self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        handler_self.wfile.write(
                            f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                        )
                        handler_self.wfile.write(jpeg_bytes)
                        handler_self.wfile.write(b"\r\n")
                        handler_self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def log_message(handler_self, _format, *_args):
                return

        self._httpd = ThreadingHTTPServer((VIDEO_HOST, VIDEO_PORT), RequestHandler)
        self._httpd.daemon_threads = True
        self._thread = Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://{VIDEO_HOST}:{VIDEO_PORT}/"

    def start(self):
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()
