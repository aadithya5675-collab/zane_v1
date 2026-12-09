#!/usr/bin/env python3
"""Hand-driving dashboard for the 2026-12 rover (no ROS): left / right ESC duty
straight on the pins, from a web page -- for feeling out what sand needs.

    python3 tools/drive_dashboard.py            -> http://<pi>:8090/

Pins (not the planner's mirrored numbers): this ESC goes FORWARD at <= 7.0 %
and BACKWARD at >= 8.0 %, 7.5 % stops (RC range ~5-10 %). Left GPIO 13,
right GPIO 12. A drive holds until STOP. Deadman: no word from the page for
1 s -> both sides neutral. Nothing else may hold the pins (stop the motor
driver / drives first).
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEFT, RIGHT, NEUTRAL, FREQ = 13, 12, 7.5, 50
LOW, HIGH = 5.0, 10.0

PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Rover drive</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:16px}
button{font-size:20px;padding:14px 18px;margin:4px;border-radius:8px;border:0}
#stop{background:#c22;color:#fff;font-size:28px;width:100%}
.row{margin:10px 0}input[type=range]{width:100%}
</style></head><body>
<h2>Rover drive (pins: fwd &le;7.0, stop 7.5, back &ge;8.0)</h2>
<div class=row>Power (how far from 7.5): <b id=pv>1.0</b>
<input id=power type=range min=0.3 max=2.5 step=0.1 value=1.0></div>
<div class=row>
<button onclick="go(1,1)">Forward (W)</button><button onclick="go(-1,-1)">Back (S)</button>
<button onclick="go(-1,1)">Turn left (A)</button><button onclick="go(1,-1)">Turn right (D)</button>
<button onclick="go(0,1)">Left: right only</button><button onclick="go(1,0)">Right: left only</button></div>
<div class=row>Left pin %: <b id=lv>7.5</b><input id=l type=range min=5 max=10 step=0.05 value=7.5></div>
<div class=row>Right pin %: <b id=rv>7.5</b><input id=r type=range min=5 max=10 step=0.05 value=7.5></div>
<button id=stop onclick="stop()">STOP (space)</button>
<p id=st>-</p>
<script>
const $=id=>document.getElementById(id);
let L=7.5,R=7.5;
function show(){$('lv').textContent=L.toFixed(2);$('rv').textContent=R.toFixed(2);$('l').value=L;$('r').value=R;}
function send(){fetch('/set',{method:'POST',body:JSON.stringify({left:L,right:R})})
 .then(r=>r.json()).then(j=>{$('st').textContent='pins now: left '+j.left.toFixed(2)+'  right '+j.right.toFixed(2)})
 .catch(()=>{$('st').textContent='NO LINK - rover stopped by deadman'});}
function go(a,b){const p=+$('power').value;L=7.5-a*p;R=7.5-b*p;show();send();}
function stop(){L=7.5;R=7.5;show();send();}
$('power').oninput=()=>$('pv').textContent=$('power').value;
$('l').oninput=()=>{L=+$('l').value;show();send();};
$('r').oninput=()=>{R=+$('r').value;show();send();};
document.onkeydown=e=>{const k=e.key.toLowerCase();
 if(k=='w')go(1,1);else if(k=='s')go(-1,-1);else if(k=='a')go(-1,1);else if(k=='d')go(1,-1);
 else if(k==' '){stop();e.preventDefault();}};
setInterval(send,300);   // heartbeat: holds the drive; the Pi stops after 1 s of silence
show();
</script></body></html>"""


class Pins:
    def __init__(self, gpio=None):
        self.lock = threading.Lock()
        self.duty = {LEFT: NEUTRAL, RIGHT: NEUTRAL}
        self.seen = time.monotonic()
        self.gpio = gpio
        if gpio is not None:
            self.h = gpio.gpiochip_open(4)
            for p in (LEFT, RIGHT):
                gpio.gpio_claim_output(self.h, p, 0)
        self.write(NEUTRAL, NEUTRAL)

    def write(self, left, right):
        left = min(HIGH, max(LOW, float(left)))
        right = min(HIGH, max(LOW, float(right)))
        with self.lock:
            self.seen = time.monotonic()
            for pin, d in ((LEFT, left), (RIGHT, right)):
                if d != self.duty[pin] or self.gpio is None:
                    self.duty[pin] = d
                    if self.gpio is not None:
                        self.gpio.tx_pwm(self.h, pin, FREQ, d)
            return self.duty[LEFT], self.duty[RIGHT]

    def deadman(self, after=1.0):
        while True:
            time.sleep(0.2)
            if time.monotonic() - self.seen > after and self.duty != {LEFT: NEUTRAL, RIGHT: NEUTRAL}:
                self.write(NEUTRAL, NEUTRAL)


def serve(pins, port=8090):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/set':
                self.send_error(404)
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                left, right = pins.write(req['left'], req['right'])
            except (ValueError, KeyError, TypeError):
                left, right = pins.write(NEUTRAL, NEUTRAL)
            out = json.dumps({'left': left, 'right': right}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(out)

    threading.Thread(target=pins.deadman, daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0', port), H).serve_forever()


def _self_check():
    p = Pins(gpio=None)
    assert p.write(12, 1) == (10.0, 5.0)                 # clamped to the RC range
    p.write(6.5, 8.5)
    p.seen -= 5
    t = threading.Thread(target=p.deadman, daemon=True)
    t.start()
    time.sleep(0.5)
    assert p.duty == {LEFT: NEUTRAL, RIGHT: NEUTRAL}     # silence -> stopped


if __name__ == '__main__':
    import sys
    if '--check' in sys.argv:
        _self_check()
        print('self-check ok')
    else:
        import lgpio
        pins = Pins(lgpio)
        try:
            print('drive dashboard on http://<pi>:8090/', flush=True)
            serve(pins)
        finally:
            pins.write(NEUTRAL, NEUTRAL)
            time.sleep(0.3)
            for pin in (LEFT, RIGHT):
                lgpio.tx_pwm(pins.h, pin, FREQ, 0)
