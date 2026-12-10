"""Top-down map of what the rover knows, in the start frame (x ahead at the
start, y left; the gyro heading and dead-reckoned position), served live as
MJPEG (operator 2026-12-09: "a visualized map", after it reversed into a low
rock it had forgotten).

  green dots  -- this LiDAR scan
  red         -- remembered hazards (the camera's low obstacles and craters)
  white box   -- the rover's footprint (bucket end marked), its heading
  grey line   -- where it has been
  yellow      -- the planned path (grid A*), as planned

Pure numpy + OpenCV for ``render``; ``MapServer`` serves the JPEG on a port.
"""
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def render(pose, footprint, scan=(), memory=(), trail=(), path=(), status='',
           size=(720, 540), scale=120.0, view=(5.0, 3.6), candidates=(), tof=None):
    """BGR image. ``pose`` (x, y, yaw) and every point in the start frame;
    ``footprint``: body-frame corners. ``scale`` px per metre; the view is
    ``view`` m wide and high, scrolled to keep the rover in its lower middle."""
    w, h = size
    img = np.full((h, w, 3), 24, np.uint8)
    x, y, yaw = pose
    ox = x - 0.3 * h / scale                # the rover 30 % up from the bottom

    def px(p):                              # start frame -> pixel (x up, y left)
        return (int(w / 2 - (p[1] - y) * scale), int(h - (p[0] - ox) * scale))

    # 0.5 m grid
    for gx in np.arange(math.floor(ox * 2) / 2, ox + view[0], 0.5):
        v = px((gx, y))[1]
        cv2.line(img, (0, v), (w, v), (48, 48, 48), 1)
    for gy in np.arange(math.floor((y - view[1]) * 2) / 2, y + view[1], 0.5):
        u = px((x, gy))[0]
        cv2.line(img, (u, 0), (u, h), (48, 48, 48), 1)
    if len(trail) > 1:
        cv2.polylines(img, [np.array([px(p) for p in trail], np.int32)], False, (120, 120, 120), 2)
    for p in memory:
        cv2.circle(img, px(p), 3, (40, 40, 235), -1)
    for p in candidates:                    # camera craters: place/size only, until the ToF confirms
        cv2.circle(img, px(p), 2, (0, 140, 255), -1)
    for p in scan:
        cv2.circle(img, px(p), 2, (60, 220, 60), -1)
    if len(path):
        cv2.polylines(img, [np.array([px(p) for p in path], np.int32)], False, (0, 220, 255), 2)
    c, s = math.cos(yaw), math.sin(yaw)
    corners = [(x + c * a - s * b, y + s * a + c * b) for a, b in footprint]
    cv2.polylines(img, [np.array([px(p) for p in corners], np.int32)], True, (255, 255, 255), 2)
    rear = min(a for a, _ in footprint)
    back = [(x + c * rear - s * b, y + s * rear + c * b) for b in (-0.2, 0.2)]
    cv2.line(img, px(back[0]), px(back[1]), (255, 160, 0), 4)          # bucket end
    cv2.arrowedLine(img, px((x, y)), px((x + 0.5 * c, y + 0.5 * s)), (255, 255, 255), 2)
    cv2.putText(img, status[:90], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    if tof is not None:                     # (spot xy, range m, flat m, drop m)
        spot, r, flat, drop = tof
        hole = not math.isfinite(r) or r > flat + drop
        colour = (60, 60, 255) if hole else (255, 255, 0)
        cv2.circle(img, px(spot), 7, colour, 2)
        text = 'no echo' if not math.isfinite(r) else f'{r * 100:.1f} cm'
        cv2.putText(img, f'ToF {text}  flat {flat * 100:.1f}  crater > {(flat + drop) * 100:.1f}',
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
    cv2.putText(img, '0.5 m  green LiDAR  red avoided  orange camera crater  cyan ToF spot  yellow path',
                (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    return img


class MapServer:
    """MJPEG of the latest map on ``port`` (as marker_node's camera view)."""

    def __init__(self, port, log=print):
        self.jpeg = None
        self.running = True
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == '/all':          # camera (marker_node :8080) and this map side by side
                    host = self.headers.get('Host', 'localhost').split(':')[0]
                    page = (f'<html><body style="background:#111;margin:0">'
                            f'<img src="http://{host}:8080/" style="width:49%">'
                            f'<img src="/" style="width:49%"></body></html>').encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.end_headers()
                    self.wfile.write(page)
                    return
                if self.path != '/':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                try:
                    while server.running:
                        if server.jpeg is not None:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                                             + server.jpeg + b'\r\n')
                        time.sleep(0.2)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        try:
            self.httpd = ThreadingHTTPServer(('0.0.0.0', port), Handler)
        except OSError as err:
            log(f'no map view on :{port}: {err}')
            self.httpd = None
            return
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        log(f'map view on http://<pi>:{port}/')

    def show(self, img):
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.jpeg = buf.tobytes()


def _self_check():
    fp = [(0.319, 0.2625), (0.319, -0.2625), (-0.541, -0.2625), (-0.541, 0.2625)]
    img = render((1.0, 0.2, 0.3), fp, scan=[(2.0, 0.0)], memory=[(1.5, 0.5)],
                 trail=[(0, 0), (1.0, 0.2)], path=[(1.0, 0.2), (2.0, -0.3)], status='test')
    assert img.shape == (540, 720, 3) and img.std() > 1


if __name__ == '__main__':
    _self_check()
    print('self-check ok')
