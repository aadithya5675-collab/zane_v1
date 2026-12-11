#!/usr/bin/env python3
"""Live Pi Camera (rpicam-vid, MJPEG) and the USB webcam side by side:
http://<pi>:8092/  (each alone: /pi, /usb)

  python3 tools/picam_stream.py [--port 8092] [--width 1280 --height 720 --fps 15]
                                [--usb /dev/v4l/by-id/...-video-index0 | --usb '']

Needs rpicam-apps (built from raspberrypi/rpicam-apps on the Ubuntu Pi,
2026-12-11). One rpicam-vid feeds every viewer.
"""
import argparse
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

latest = {'pi': None, 'usb': None}
USB = '/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Lenovo_FHD_Webcam_Audio_SN0001-video-index0'


def capture(args):
    cmd = ['rpicam-vid', '-n', '-t', '0', '--codec', 'mjpeg', '--width', str(args.width),
           '--height', str(args.height), '--framerate', str(args.fps), '-o', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    buf = b''
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            break
        buf += chunk
        while True:                      # cut whole JPEGs out of the stream
            a = buf.find(b'\xff\xd8')
            b = buf.find(b'\xff\xd9', a + 2)
            if a < 0 or b < 0:
                break
            latest['pi'] = buf[a:b + 2]
            buf = buf[b + 2:]


def capture_usb(args):
    import cv2
    cap = cv2.VideoCapture(args.usb, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.5)
            continue
        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            latest['usb'] = jpg.tobytes()


PAGE = (b'<html><body style="background:#111;margin:0;color:#ccc;font-family:sans-serif">'
        b'<div style="display:flex"><div style="width:50%">Pi Camera 3 Wide NoIR<br>'
        b'<img src="/pi" style="width:100%"></div><div style="width:50%">Lenovo webcam<br>'
        b'<img src="/usb" style="width:100%"></div></div></body></html>')


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        source = {'/pi': 'pi', '/usb': 'usb'}.get(self.path)
        if source is None:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(PAGE)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        try:
            while True:
                if latest[source] is not None:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + latest[source] + b'\r\n')
                time.sleep(0.06)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8092)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--usb', default=USB, help="USB webcam device; '' = none")
    args = ap.parse_args()
    threading.Thread(target=capture, args=(args,), daemon=True).start()
    if args.usb:
        threading.Thread(target=capture_usb, args=(args,), daemon=True).start()
    print(f'Pi camera on http://0.0.0.0:{args.port}/', flush=True)
    ThreadingHTTPServer(('0.0.0.0', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
