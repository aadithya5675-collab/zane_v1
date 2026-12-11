#!/usr/bin/env python3
"""Rover dashboard (2026-12-11): one page to watch, drive and run the rover.

    source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash
    python3 tools/rover_dashboard.py            -> http://<pi>:8095/

  * views    the camera (marker_node :8080) and the map (navigator :8081:
             LiDAR, ToF spot, camera craters, path), while the stack runs
  * stack    Start = tools/lidar_drive.sh with the mission and these
             settings, PAUSED (nothing moves); Stop = everything off
  * auto     GO = /nav_enable true: the mission runs; PAUSE = false
  * manual   hold an arrow to drive (only while paused); deadman 0.3 s
  * bucket   EXCAVATE / DUMP / IDLE / STOP / RELAX on /excavator/cmd
  * settings mission steps, camera obstacles / craters, ToF, tolerances:
             saved here, used at the next Start
"""
import json
import math
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, Float32, String

HOME = os.path.expanduser('~')
REPO = os.path.join(HOME, 'zane_v1')
SETTINGS = os.path.join(HOME, 'bags', 'dashboard_settings.json')
SETFILE = '/tmp/dashboard_overrides.yaml'
DEFAULTS = {
    'mission_steps': 'go 6 0; dig; go 4 -90; dump',
    'camera_obstacles': True,
    'camera_craters': True,
    'tof_crater': True,
    'replay': False,
    'seek_tof_drop': 0.07,
    'seek_tof_confirm': 6,
    'seek_left_cost': 3.0,
    'seek_stop_distance': 0.55,
    'depth_min_height': 0.045,
}


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(SETTINGS) as f:
            s.update({k: v for k, v in json.load(f).items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return s


def overrides(s):
    """The settings as lidar_drive.sh SETFILE lines."""
    kinds = [k for k, on in (('obstacle', s['camera_obstacles']), ('crater', s['camera_craters'])) if on]
    lines = {
        'start_paused': 'true',
        'mission_steps': json.dumps(s['mission_steps']),
        'seek_camera_hazards': 'true' if kinds else 'false',
        'seek_tof_crater': 'true' if s['tof_crater'] else 'false',
        'seek_tof_drop': s['seek_tof_drop'],
        'seek_tof_confirm': int(s['seek_tof_confirm']),
        'seek_left_cost': s['seek_left_cost'],
        'seek_stop_distance': s['seek_stop_distance'],
        'depth_min_height': s['depth_min_height'],
    }
    if kinds:
        lines['depth_kinds'] = '[' + ', '.join(kinds) + ']'
        lines['hazard_classes'] = '[' + ', '.join(kinds) + ']'
    return ''.join(f'{k}: {v}\n' for k, v in lines.items())


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('rover_dashboard')
        self.cmd = self.node.create_publisher(Twist, '/cmd_vel_safe', 10)
        self.enable = self.node.create_publisher(Bool, '/nav_enable', 10)
        self.bucket = self.node.create_publisher(String, '/excavator/cmd', 10)
        self.state = {'nav': '', 'tof': None, 'bucket': '', 'enabled': False}
        self.node.create_subscription(String, '/nav_status', lambda m: self._set('nav', m.data), 10)
        self.node.create_subscription(Float32, '/tof/range', lambda m: self._set('tof', m.data),
                                      qos_profile_sensor_data)
        self.node.create_subscription(String, '/excavator/status', lambda m: self._set('bucket', m.data), 10)
        self.drive = (0.0, 0.0)
        self.drive_at = 0.0
        self.driving = False
        self.node.create_timer(0.1, self._tick)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def _set(self, k, v):
        self.state[k] = v

    def _tick(self):
        """Manual drive: repeat while the page holds the button; one stop after."""
        fresh = time.monotonic() - self.drive_at < 0.3
        if fresh and not self.state['enabled']:
            t = Twist()
            t.linear.x, t.angular.z = self.drive
            self.cmd.publish(t)
            self.driving = True
        elif self.driving:
            self.cmd.publish(Twist())
            self.driving = False

    def set_enabled(self, on):
        self.state['enabled'] = on
        for _ in range(3):
            self.enable.publish(Bool(data=on))

    def stop_all(self):
        self.set_enabled(False)
        self.drive_at = 0.0
        for _ in range(3):
            self.cmd.publish(Twist())
        self.bucket.publish(String(data='STOP'))


def stack_running():
    return subprocess.run(['tmux', 'has-session', '-t', 'drive'], capture_output=True).returncode == 0


def start_stack(s):
    with open(SETFILE, 'w') as f:
        f.write(overrides(s))
    env = dict(os.environ, MISSION='1', SETFILE=SETFILE)
    if s['replay']:
        env['REPLAY'] = '1'
    name = time.strftime('dash_%H%M%S')
    subprocess.Popen(['bash', os.path.join(REPO, 'tools', 'lidar_drive.sh'), 'start', name],
                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return name


def stop_stack():
    subprocess.Popen(['bash', os.path.join(REPO, 'tools', 'lidar_drive.sh'), 'stop'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


PAGE = r"""<!doctype html><html><head><meta name=viewport content="width=device-width">
<title>Rover dashboard</title><style>
body{font-family:sans-serif;background:#111;color:#eee;margin:10px}
.views{display:flex;gap:8px}.views div{flex:1}.views img{width:100%;background:#222;min-height:200px}
button{font-size:17px;padding:10px 14px;margin:3px;border-radius:7px;border:0;background:#444;color:#fff}
.go{background:#1a7f37}.stop{background:#c22;font-size:22px}.warn{background:#a60}
.panel{background:#1c1c1c;border-radius:8px;padding:8px 12px;margin:8px 0}
#status{font-family:monospace;font-size:13px;white-space:pre-wrap}
.pad button{width:70px;height:60px;font-size:26px;user-select:none;touch-action:none}
label{display:inline-block;margin:4px 12px 4px 0}input[type=number]{width:80px}
textarea{width:100%;font-size:15px}h3{margin:4px 0}
</style></head><body>
<div class=views><div>Camera<br><img id=cam></div><div>Map (LiDAR / ToF / craters / path)<br><img id=map></div></div>
<div class=panel id=status>...</div>
<div class=panel><button class=stop onclick="post('/stop_all')">STOP ALL</button>
 <button onclick="post('/stack/start')">Start sensors (paused)</button>
 <button class=warn onclick="post('/stack/stop')">Stop everything</button>
 <button class=go onclick="post('/auto/go')">GO autonomous</button>
 <button onclick="post('/auto/pause')">PAUSE</button></div>
<div class=panel><h3>Manual (only while paused)</h3>
 <label>speed m/s <input id=v type=number step=0.01 value=0.12></label>
 <label>turn rad/s <input id=w type=number step=0.05 value=0.6></label>
 <div class=pad><span style="display:inline-block;width:76px"></span><button data-d="1,0">&#8593;</button><br>
 <button data-d="0,1">&#8592;</button><button data-d="-1,0">&#8595;</button><button data-d="0,-1">&#8594;</button></div></div>
<div class=panel><h3>Bucket</h3>
 <button onclick="bucket('EXCAVATE')">EXCAVATE</button><button onclick="bucket('DUMP')">DUMP</button>
 <button onclick="bucket('IDLE')">IDLE pose</button><button onclick="bucket('STOP')">STOP</button>
 <button onclick="bucket('RELAX')">RELAX</button></div>
<div class=panel><h3>Settings (used at the next Start)</h3>
 Mission steps (go METRES DEGREES-from-start; dig; dump):<br><textarea id=mission_steps rows=2></textarea><br>
 <label><input type=checkbox id=camera_obstacles> camera finds obstacles</label>
 <label><input type=checkbox id=camera_craters> camera finds craters</label>
 <label><input type=checkbox id=tof_crater> ToF crater check</label>
 <label><input type=checkbox id=replay> replay saved path (camera off)</label><br>
 <label>ToF crater past flat (m) <input type=number step=0.01 id=seek_tof_drop></label>
 <label>ToF readings in a row <input type=number step=1 id=seek_tof_confirm></label>
 <label>left cost (right preference) <input type=number step=0.5 id=seek_left_cost></label>
 <label>stop distance (m) <input type=number step=0.05 id=seek_stop_distance></label>
 <label>camera min obstacle height (m) <input type=number step=0.005 id=depth_min_height></label><br>
 <button onclick="save()">Save settings</button> <span id=saved></span></div>
<script>
const host=location.hostname;
function post(p,b){return fetch(p,{method:'POST',body:b?JSON.stringify(b):''}).then(r=>r.json()).then(j=>{if(j.msg)status_extra=j.msg;return j})}
function bucket(c){post('/bucket',{cmd:c})}
let status_extra='';
let drive=null;
document.querySelectorAll('.pad button').forEach(b=>{
 const [a,t]=b.dataset.d.split(',').map(Number);
 const go=e=>{e.preventDefault();drive=[a*+v.value,t*+w.value]};
 const end=()=>{drive=null};
 b.addEventListener('pointerdown',go);b.addEventListener('pointerup',end);b.addEventListener('pointerleave',end);});
setInterval(()=>{if(drive)post('/drive',{v:drive[0],w:drive[1]})},100);
const keys=['mission_steps','camera_obstacles','camera_craters','tof_crater','replay','seek_tof_drop','seek_tof_confirm','seek_left_cost','seek_stop_distance','depth_min_height'];
fetch('/settings').then(r=>r.json()).then(s=>keys.forEach(k=>{const e=document.getElementById(k);if(e.type=='checkbox')e.checked=s[k];else e.value=s[k]}));
function save(){const s={};keys.forEach(k=>{const e=document.getElementById(k);s[k]=e.type=='checkbox'?e.checked:(e.type=='number'?+e.value:e.value)});
 post('/settings',s).then(j=>{document.getElementById('saved').textContent=j.ok?'saved':'NOT saved: '+j.msg})}
let running=null;
setInterval(()=>fetch('/state').then(r=>r.json()).then(s=>{
 if(s.running!==running){running=s.running;
  document.getElementById('cam').src=running?`http://${host}:8080/`:'';document.getElementById('map').src=running?`http://${host}:8081/`:'';}
 document.getElementById('status').textContent=
  `stack: ${s.running?'RUNNING':'off'}   autonomy: ${s.enabled?'GO':'paused'}   ToF: ${s.tof==null?'-':(isFinite(s.tof)?(s.tof*100).toFixed(1)+' cm':'no echo')}\n`+
  `nav: ${s.nav}\nbucket: ${s.bucket}\n${status_extra}`}),500);
</script></body></html>"""


def make_handler(ros):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(n) if n else b''
            return json.loads(raw) if raw else {}

        def do_GET(self):
            if self.path == '/state':
                st = dict(ros.state, running=stack_running())
                tof = st['tof']
                st['tof'] = None if tof is None else (tof if math.isfinite(tof) else 'inf')
                return self._json(st)
            if self.path == '/settings':
                return self._json(load_settings())
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                data = self._body()
            except ValueError:
                return self._json({'ok': False, 'msg': 'bad request'}, 400)
            p = self.path
            if p == '/stop_all':
                ros.stop_all()
                return self._json({'ok': True, 'msg': 'STOP ALL sent'})
            if p == '/stack/start':
                if stack_running():
                    return self._json({'ok': False, 'msg': 'already running'})
                ros.state['enabled'] = False
                return self._json({'ok': True, 'msg': f'starting {start_stack(load_settings())} (paused)'})
            if p == '/stack/stop':
                ros.stop_all()
                stop_stack()
                return self._json({'ok': True, 'msg': 'stopping everything'})
            if p == '/auto/go':
                if not stack_running():
                    return self._json({'ok': False, 'msg': 'start the sensors first'})
                ros.set_enabled(True)
                return self._json({'ok': True, 'msg': 'autonomous: GO'})
            if p == '/auto/pause':
                ros.set_enabled(False)
                return self._json({'ok': True, 'msg': 'paused'})
            if p == '/drive':
                if ros.state['enabled']:
                    return self._json({'ok': False, 'msg': 'PAUSE autonomy to drive by hand'})
                v = max(-0.25, min(0.25, float(data.get('v', 0.0))))
                w = max(-1.0, min(1.0, float(data.get('w', 0.0))))
                ros.drive, ros.drive_at = (v, w), time.monotonic()
                return self._json({'ok': True})
            if p == '/bucket':
                cmd = str(data.get('cmd', '')).upper()
                if cmd not in ('EXCAVATE', 'DUMP', 'IDLE', 'STOP', 'RELAX'):
                    return self._json({'ok': False, 'msg': f'unknown bucket command {cmd}'}, 400)
                ros.bucket.publish(String(data=cmd))
                return self._json({'ok': True, 'msg': f'bucket {cmd}'})
            if p == '/settings':
                s = load_settings()
                try:
                    for k, v in data.items():
                        if k not in DEFAULTS:
                            continue
                        s[k] = type(DEFAULTS[k])(v)
                    from rover_obstacle_avoidance.mission import parse
                    parse(s['mission_steps'])
                except (ValueError, TypeError) as err:
                    return self._json({'ok': False, 'msg': str(err)})
                os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
                with open(SETTINGS, 'w') as f:
                    json.dump(s, f, indent=1)
                return self._json({'ok': True, 'msg': 'settings saved (used at the next Start)'})
            return self._json({'ok': False, 'msg': 'unknown'}, 404)
    return Handler


def main():
    ros = Ros()
    port = 8095
    print(f'rover dashboard on http://0.0.0.0:{port}/', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), make_handler(ros)).serve_forever()


if __name__ == '__main__':
    main()
