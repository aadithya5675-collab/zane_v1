#!/usr/bin/env python3
"""Bucket tuning dashboard: lift / tilt live, every routine value editable,
EXCAVATE / DUMP / IDLE / STOP / RELAX buttons -- a web page on :8091 that
talks to excavator_node over /excavator/cmd (CONFIG, SET, routines).

Needs excavator_node running (and the motor driver for the routines' drive).
Values typed here change the running controller only; the "values" box at
the bottom is what to put in rover_params.yaml to keep them.

    python3 tools/bucket_dashboard.py      -> http://<pi>:8091/
"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
import yaml
from rclpy.node import Node
from std_msgs.msg import String

PARAMS = os.path.expanduser(
    '~/zane_v1/install/rover_obstacle_avoidance/share/rover_obstacle_avoidance/config/rover_params.yaml')
FIELDS = ['idle', 'dig_start', 'dig_end_tilt', 'dig_entry_speed', 'dig_entry_time', 'dig_speed',
          'dig_time', 'dig_shake', 'dump_tilt', 'dump_hold', 'dump_speed', 'dump_time',
          'tilt_per_lift']
HELP = {'idle': 'lift, tilt', 'dig_start': 'lift, tilt', 'dig_end_tilt': 'deg',
        'dig_entry_speed': 'm/s (- back)', 'dig_entry_time': 's', 'dig_speed': 'm/s (- back)',
        'dig_time': 's', 'dig_shake': '+-lift, +-tilt, Hz', 'dump_tilt': 'deg', 'dump_hold': 's',
        'dump_speed': 'm/s (+ fwd)', 'dump_time': 's', 'tilt_per_lift': 'level-keeping'}

PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Bucket tuning</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:16px;max-width:760px}
button{font-size:18px;padding:12px 16px;margin:4px;border-radius:8px;border:0}
.big{font-size:24px;background:#2a7;color:#fff}.dump{background:#27a}.stop{background:#c22;color:#fff}
input[type=range]{width:100%}td{padding:4px}input[type=text]{width:150px;font-size:16px}
pre{background:#222;padding:8px}
</style></head><body>
<h2>Bucket tuning</h2>
<p id=st>status: -</p>
<div>Lift <b id=lv>270</b><input id=lift type=range min=0 max=270 step=1 value=270></div>
<div>Tilt <b id=tv>30</b><input id=tilt type=range min=0 max=270 step=1 value=30></div>
<button class="big" onclick="cmd('EXCAVATE')">EXCAVATE</button>
<button class="big dump" onclick="cmd('DUMP')">DUMP</button>
<button onclick="cmd('IDLE')">IDLE</button>
<button class=stop onclick="cmd('STOP')">STOP</button>
<button onclick="cmd('RELAX')">RELAX</button>
<h3>Routine values (Apply sends them to the running bucket)</h3>
<table id=tbl></table>
<button onclick="applyAll()">Apply</button>
<p id=reply></p>
<h3>Values (rover_params.yaml, excavator:)</h3><pre id=vals></pre>
<script>
const $=id=>document.getElementById(id);
let V=__VALUES__;const H=__HELP__;
function cmd(c){fetch('/cmd',{method:'POST',body:c}).then(r=>r.text()).then(t=>$('reply').textContent=t);}
function fmt(v){return Array.isArray(v)?v.join(', '):String(v);}
function table(){let h='';for(const k in V)h+=`<tr><td>${k}</td><td><input type=text id="f_${k}" value="${fmt(V[k])}"></td><td>${H[k]}</td></tr>`;
 $('tbl').innerHTML=h;vals();}
function vals(){let s='';for(const k in V)s+=`    ${k}: ${Array.isArray(V[k])?'['+V[k].join(', ')+']':V[k]}\\n`;$('vals').textContent=s;}
async function applyAll(){let out=[];for(const k in V){const nums=$('f_'+k).value.split(/[ ,]+/).filter(x=>x).map(Number);
  if(nums.some(isNaN)){out.push(k+': not a number');continue;}
  const r=await (await fetch('/cmd',{method:'POST',body:'CONFIG '+k+' '+nums.join(' ')})).text();
  if(r.startsWith('OK'))V[k]=Array.isArray(V[k])?nums:nums[0];out.push(r);}
 $('reply').textContent=out.filter(x=>!x.startsWith('OK')).join(' | ')||'applied';vals();}
let t=null;function setServo(axis,v){$(axis=='LIFT'?'lv':'tv').textContent=v;clearTimeout(t);
 t=setTimeout(()=>cmd('SET '+axis+' '+v),120);}
$('lift').oninput=e=>setServo('LIFT',e.target.value);$('tilt').oninput=e=>setServo('TILT',e.target.value);
setInterval(()=>fetch('/status').then(r=>r.text()).then(s=>$('st').textContent='status: '+s),500);
table();
</script></body></html>"""


def load_values():
    try:
        p = yaml.safe_load(open(PARAMS))['excavator']['ros__parameters']
    except (OSError, KeyError, TypeError):
        p = {}
    return {k: p[k] for k in FIELDS if k in p}


class Bridge(Node):
    def __init__(self):
        super().__init__('bucket_dashboard')
        self.pub = self.create_publisher(String, '/excavator/cmd', 10)
        self.status, self.reply = '-', ''
        self.create_subscription(String, '/excavator/status', self.on_status, 10)

    def on_status(self, msg):
        if msg.data.startswith(('OK', 'ERR')):
            self.reply = msg.data
        else:
            self.status = msg.data

    def send(self, text):
        self.reply = ''
        self.pub.publish(String(data=text))


def main():
    rclpy.init()
    node = Bridge()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    page = (PAGE.replace('__VALUES__', json.dumps(load_values()))
            .replace('__HELP__', json.dumps(HELP))).encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind='text/plain'):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.end_headers()
            self.wfile.write(body.encode() if isinstance(body, str) else body)

        def do_GET(self):
            if self.path == '/status':
                self.reply(node.status)
            else:
                self.reply(page, 'text/html')

        def do_POST(self):
            text = self.rfile.read(int(self.headers.get('Content-Length', 0))).decode()[:200]
            if not text.strip():
                self.reply('ERR empty')
                return
            node.send(text.strip())
            for _ in range(20):                      # the controller answers OK/ERR
                if node.reply:
                    break
                threading.Event().wait(0.05)
            self.reply(node.reply or f'sent {text.strip()}')

    print('bucket dashboard on http://<pi>:8091/', flush=True)
    ThreadingHTTPServer(('0.0.0.0', 8091), H).serve_forever()


if __name__ == '__main__':
    main()
