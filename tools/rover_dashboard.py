#!/usr/bin/env python3
"""Rover dashboard (2026-12-11): one page to watch, drive and run the rover.

    source /opt/ros/jazzy/setup.bash; source ~/zane_v1/install/setup.bash
    python3 tools/rover_dashboard.py            -> http://<pi>:8095/

  * views    camera (marker_node :8080) and map (navigator :8081: LiDAR,
             ToF spot, camera craters, path) while the sensors run
  * sensors  Start = tools/lidar_drive.sh with the mission and the saved
             settings, PAUSED (nothing drives); Stop = everything off
  * auto     GO = /nav_enable true: the mission runs; PAUSE = false
  * drive    hold an arrow (or the keyboard) while paused; deadman 0.3 s
  * bucket   EXCAVATE / DUMP / IDLE / STOP / RELAX on /excavator/cmd
  * mission  the steps (go METRES DEGREES, dig, dump) and the settings:
             saved, used at the next Start (or Save & restart)
Keys: arrows / WASD drive, Space = STOP ALL, G = GO, P = PAUSE.
"""
import json
import math
import os
import re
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


def parse_status(text):
    """/nav_status 'k=v ... reason=free text' -> dict."""
    out = {}
    head, _, reason = text.partition(' reason=')
    for k, v in re.findall(r'(\w+)=(\S+)', head):
        out[k] = v
    out['reason'] = reason
    return out


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node('rover_dashboard')
        self.cmd = self.node.create_publisher(Twist, '/cmd_vel_safe', 10)
        self.enable = self.node.create_publisher(Bool, '/nav_enable', 10)
        self.bucket = self.node.create_publisher(String, '/excavator/cmd', 10)
        self.state = {'nav': {}, 'nav_at': 0.0, 'tof': None, 'tof_at': 0.0,
                      'bucket': '', 'bucket_at': 0.0, 'enabled': False}
        self.node.create_subscription(String, '/nav_status', self._nav, 10)
        self.node.create_subscription(Float32, '/tof/range', self._tof, qos_profile_sensor_data)
        self.node.create_subscription(String, '/excavator/status', self._bucket, 10)
        self.drive = (0.0, 0.0)
        self.drive_at = 0.0
        self.driving = False
        self.node.create_timer(0.1, self._tick)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def _nav(self, m):
        nav = parse_status(m.data)
        self.state['nav'], self.state['nav_at'] = nav, time.monotonic()
        if nav.get('enabled') in ('True', 'False'):         # the navigator's own word wins
            self.state['enabled'] = nav['enabled'] == 'True'

    def _tof(self, m):
        self.state['tof'], self.state['tof_at'] = m.data, time.monotonic()

    def _bucket(self, m):
        self.state['bucket'], self.state['bucket_at'] = m.data, time.monotonic()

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
        self.drive_at = 0.0
        for _ in range(3):
            self.enable.publish(Bool(data=on))

    def stop_all(self):
        self.set_enabled(False)
        for _ in range(3):
            self.cmd.publish(Twist())
        self.bucket.publish(String(data='STOP'))


def stack_running():
    return subprocess.run(['tmux', 'has-session', '-t', 'drive'], capture_output=True).returncode == 0


def run_script(*args, env=None):
    subprocess.Popen(['bash', os.path.join(REPO, 'tools', 'lidar_drive.sh'), *args],
                     env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def start_stack(s):
    with open(SETFILE, 'w') as f:
        f.write(overrides(s))
    env = dict(os.environ, MISSION='1', SETFILE=SETFILE)
    if s['replay']:
        env['REPLAY'] = '1'
    name = time.strftime('dash_%H%M%S')
    run_script('start', name, env=env)
    return name


PAGE = r"""<!doctype html><html><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Zane rover</title><style>
:root{--bg:#0e1116;--card:#171b22;--line:#262c36;--text:#e8ecf1;--mut:#8b95a3;--green:#22a559;--red:#e5383b;--amber:#e09b1a;--blue:#3b82f6}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.35 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:12px;padding:10px 14px;background:#0b0d11ee;border-bottom:1px solid var(--line);backdrop-filter:blur(6px)}
header h1{font-size:17px;margin:0;font-weight:650}
.dot{width:10px;height:10px;border-radius:50%;background:var(--red)}.dot.ok{background:var(--green)}
.badge{padding:5px 12px;border-radius:99px;font-weight:700;letter-spacing:.04em;font-size:13px;background:#333}
.badge.OFF{background:#3a3f48}.badge.STARTING{background:var(--amber);color:#111}.badge.PAUSED{background:var(--blue)}
.badge.AUTONOMOUS{background:var(--green)}.badge.DONE{background:#7c4dff}
#step{color:var(--mut);flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
button{font:inherit;border:0;border-radius:10px;padding:11px 14px;background:#2a313c;color:var(--text);cursor:pointer;font-weight:600}
button:hover{filter:brightness(1.15)}button:active{transform:scale(.97)}button:disabled{opacity:.35;cursor:not-allowed;transform:none}
.stopall{background:var(--red);font-size:17px;padding:11px 20px}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(300px,1fr);grid-template-areas:"views side" "plan side";gap:0 12px;padding:12px;align-items:start}
#vw{grid-area:views}#pl{grid-area:plan}aside{grid-area:side}
@media(max-width:900px){main{grid-template-columns:1fr;grid-template-areas:"views" "side" "plan"}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 14px;margin-bottom:12px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:0 0 10px}
.views{display:grid;grid-template-columns:1fr 1fr;gap:10px}@media(max-width:700px){.views{grid-template-columns:1fr}}
.view{position:relative;background:#000;border-radius:10px;overflow:hidden;aspect-ratio:4/3;display:flex;align-items:center;justify-content:center}
.view img{width:100%;height:100%;object-fit:contain;display:none}.view span{position:absolute;color:var(--mut);text-align:center;padding:10px}
.view label{position:absolute;left:8px;top:6px;font-size:12px;color:#fff;background:#0008;padding:2px 8px;border-radius:6px}
.big{width:100%;font-size:18px;padding:15px;margin-bottom:8px}.go{background:var(--green)}.pause{background:var(--blue)}.warn{background:#5b3a12}
.row{display:flex;gap:8px;flex-wrap:wrap}.row>*{flex:1}
.pad{display:grid;grid-template-columns:repeat(3,64px);grid-template-rows:repeat(3,58px);gap:6px;justify-content:center;margin:6px 0}
.pad button{font-size:24px;padding:0;touch-action:none;user-select:none}.pad .held{background:var(--green)}
.chips{display:flex;gap:6px;justify-content:center}.chip{padding:7px 12px;border-radius:99px;font-size:13px}.chip.on{background:var(--blue)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:14px}.kv b{color:var(--mut);font-weight:500}
.bar{height:8px;border-radius:4px;background:#2a313c;overflow:hidden;margin-top:4px}.bar i{display:block;height:100%;background:var(--green)}
.hint{color:var(--mut);font-size:12.5px;margin-top:6px}
.steps .s{display:flex;gap:6px;align-items:center;margin-bottom:6px}.steps select,.steps input{background:#0f1319;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px;font:inherit}
.steps input{width:78px}.steps .n{color:var(--mut);width:20px}.x{background:#3a1d1f;padding:8px 11px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px 16px}@media(max-width:600px){.grid2{grid-template-columns:1fr}}
.sw{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:6px 0;border-bottom:1px solid var(--line)}
.sw input[type=checkbox]{width:42px;height:22px;accent-color:var(--green)}
.num{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:6px 0;border-bottom:1px solid var(--line)}
.num input{width:90px;background:#0f1319;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px;font:inherit}
#toast{position:fixed;right:14px;bottom:14px;max-width:360px;background:#222a35;border:1px solid var(--line);padding:10px 14px;border-radius:10px;opacity:0;transition:.25s;z-index:9}
#toast.show{opacity:1}#toast.bad{border-color:var(--red)}
</style></head><body>
<header><div class=dot id=conn title="dashboard link"></div><h1>Zane rover</h1>
<span class="badge OFF" id=mode>OFF</span><span id=step></span>
<button class=stopall onclick="act('/stop_all')" title="Space">STOP ALL</button></header>
<main><section id=vw>
 <div class=card><div class=views>
  <div class=view><label>Camera</label><img id=cam alt=""><span id=camoff>Sensors off: press <b>Start sensors</b></span></div>
  <div class=view><label>Map: LiDAR · ToF · craters · path</label><img id=map alt=""><span id=mapoff>Sensors off</span></div>
 </div></div></section><section id=pl>
 <div class=card><h2>Mission</h2><div class=steps id=steps></div>
  <div class=row><button onclick="addStep('go')">+ Drive</button><button onclick="addStep('dig')">+ Dig</button><button onclick="addStep('dump')">+ Dump</button><button onclick="preset()">Default mission</button></div>
  <div class=hint>Drive = metres, and degrees from the START heading (0 straight, −90 right, +90 left), from where the last step ended.</div></div>
 <div class=card><h2>Settings</h2><div class=grid2>
  <div><div class=sw>Camera finds obstacles<input type=checkbox id=camera_obstacles></div>
   <div class=sw>Camera finds craters (place &amp; size)<input type=checkbox id=camera_craters></div>
   <div class=sw>ToF confirms craters<input type=checkbox id=tof_crater></div>
   <div class=sw>Replay last saved path (camera off)<input type=checkbox id=replay></div></div>
  <div><div class=num>ToF crater: past flat (m)<input type=number step=0.01 min=0.02 id=seek_tof_drop></div>
   <div class=num>ToF readings in a row<input type=number step=1 min=1 id=seek_tof_confirm></div>
   <div class=num>Right-turn preference (left cost ×)<input type=number step=0.5 min=1 id=seek_left_cost></div>
   <div class=num>Stop before obstacles (m)<input type=number step=0.05 min=0.3 id=seek_stop_distance></div>
   <div class=num>Camera: smallest obstacle (m)<input type=number step=0.005 min=0.02 id=depth_min_height></div></div></div>
  <div class=row style="margin-top:10px"><button onclick="save(false)">Save</button><button class=warn onclick="save(true)">Save &amp; restart sensors</button></div>
  <div class=hint>Settings and mission are used when the sensors start.</div></div>
</section><aside>
 <div class=card><h2>Run</h2>
  <button class=big id=sensors onclick="sensors()">Start sensors</button>
  <button class="big go" id=gobtn onclick="toggleGo()" title="G / P">GO autonomous</button>
  <div class=hint id=runhint>Start the sensors: the rover holds still (paused) until GO.</div></div>
 <div class=card><h2>Drive by hand</h2>
  <div class=pad>
   <span></span><button data-d="1,0">&#9650;</button><span></span>
   <button data-d="0,1">&#9664;</button><button onclick="act('/stop_all')" style="font-size:13px;background:#3a1d1f">STOP</button><button data-d="0,-1">&#9654;</button>
   <span></span><button data-d="-1,0">&#9660;</button><span></span></div>
  <div class=chips><button class=chip data-s="0.08,0.45">Slow</button><button class="chip on" data-s="0.12,0.6">Normal</button><button class=chip data-s="0.20,0.9">Fast</button></div>
  <div class=hint id=drivehint>Hold an arrow, or arrow keys / WASD. Only while paused.</div></div>
 <div class=card><h2>Bucket</h2>
  <div class=row><button class=big onclick="bucket('EXCAVATE')">Excavate</button><button class=big onclick="bucket('DUMP')">Dump</button></div>
  <div class=row><button onclick="bucket('IDLE')">Idle pose</button><button onclick="bucket('STOP')">Stop</button><button onclick="bucket('RELAX')">Relax</button></div>
  <div class=hint>Excavate drives backward while scooping: leave room behind.</div></div>
 <div class=card><h2>Live</h2><div class=kv>
  <b>Planner</b><span id=plan>-</span><b>Why</b><span id=why>-</span>
  <b>Heading</b><span id=yaw>-</span><b>Position</b><span id=pose>-</span>
  <b>Camera</b><span id=camst>-</span><b>Bucket</b><span id=bkt>-</span><b>ToF</b><span id=tof>-</span></div>
  <div class=bar><i id=tofbar style="width:0"></i></div></div>
</aside></main><div id=toast></div>
<script>
const $=id=>document.getElementById(id), host=location.hostname;
let S={}, speed=[0.12,0.6], drive=null, steps=[];
function toast(m,bad){const t=$('toast');t.textContent=m;t.className='show'+(bad?' bad':'');clearTimeout(t._h);t._h=setTimeout(()=>t.className='',3000)}
function act(p,b){return fetch(p,{method:'POST',body:b?JSON.stringify(b):''}).then(r=>r.json()).then(j=>{if(j.msg)toast(j.msg,!j.ok);return j}).catch(()=>toast('Pi not reachable',1))}
function bucket(c){act('/bucket',{cmd:c})}
function sensors(){if(S.running){if(confirm('Stop everything (sensors, motors, bucket)?'))act('/stack/stop')}else act('/stack/start')}
function toggleGo(){act(S.enabled?'/auto/pause':'/auto/go')}
// drive pad + keys
document.querySelectorAll('.pad button[data-d]').forEach(b=>{const [a,t]=b.dataset.d.split(',').map(Number);
 const on=e=>{e.preventDefault();drive=[a,t];b.classList.add('held')},off=()=>{drive=null;b.classList.remove('held')};
 b.addEventListener('pointerdown',on);['pointerup','pointerleave','pointercancel'].forEach(ev=>b.addEventListener(ev,off))});
document.querySelectorAll('.chip').forEach(c=>c.onclick=()=>{speed=c.dataset.s.split(',').map(Number);document.querySelectorAll('.chip').forEach(x=>x.classList.toggle('on',x===c))});
const KEYS={ArrowUp:[1,0],w:[1,0],ArrowDown:[-1,0],s:[-1,0],ArrowLeft:[0,1],a:[0,1],ArrowRight:[0,-1],d:[0,-1]};
addEventListener('keydown',e=>{if(e.target.tagName=='INPUT'||e.target.tagName=='SELECT')return;
 if(KEYS[e.key]){e.preventDefault();drive=KEYS[e.key]}else if(e.key==' '){e.preventDefault();act('/stop_all')}
 else if(e.key=='g')act('/auto/go');else if(e.key=='p')act('/auto/pause')});
addEventListener('keyup',e=>{if(KEYS[e.key])drive=null});
setInterval(()=>{if(drive)act('/drive',{v:drive[0]*speed[0],w:drive[1]*speed[1]})},100);
// mission steps
function parseSteps(t){return t.split(';').map(x=>x.trim().split(/\s+/)).filter(w=>w[0]).map(w=>w[0]=='go'?{k:'go',d:+w[1],h:+w[2]}:{k:w[0]})}
function stepsText(){return steps.map(s=>s.k=='go'?`go ${s.d} ${s.h}`:s.k).join('; ')}
function drawSteps(){$('steps').innerHTML=steps.map((s,i)=>`<div class=s><span class=n>${i+1}</span>
 <select onchange="steps[${i}].k=this.value;if(this.value=='go'){steps[${i}].d=steps[${i}].d||1;steps[${i}].h=steps[${i}].h||0}drawSteps()">
 ${['go','dig','dump'].map(k=>`<option value=${k} ${k==s.k?'selected':''}>${{go:'Drive',dig:'Dig (excavate)',dump:'Dump'}[k]}</option>`).join('')}</select>
 ${s.k=='go'?`<input type=number step=0.1 value=${s.d} onchange="steps[${i}].d=+this.value" title=metres> m
 <input type=number step=5 value=${s.h} onchange="steps[${i}].h=+this.value" title="degrees from start"> °`:''}
 <button class=x onclick="steps.splice(${i},1);drawSteps()">✕</button></div>`).join('')||'<div class=hint>No steps: add some.</div>'}
function addStep(k){steps.push(k=='go'?{k,d:1,h:0}:{k});drawSteps()}
function preset(){steps=parseSteps('go 6 0; dig; go 4 -90; dump');drawSteps()}
const KEYS2=['camera_obstacles','camera_craters','tof_crater','replay','seek_tof_drop','seek_tof_confirm','seek_left_cost','seek_stop_distance','depth_min_height'];
fetch('/settings').then(r=>r.json()).then(s=>{steps=parseSteps(s.mission_steps);drawSteps();
 KEYS2.forEach(k=>{const e=$(k);if(e.type=='checkbox')e.checked=s[k];else e.value=s[k]})});
function save(restart){const s={mission_steps:stepsText()};KEYS2.forEach(k=>{const e=$(k);s[k]=e.type=='checkbox'?e.checked:+e.value});
 act('/settings',s).then(j=>{if(j&&j.ok&&restart)act('/stack/restart')})}
// state
let shown=null;
// a stream server comes up seconds after the sensors start: retry until it answers
// (the stream servers answer only '/': no cache-busting query; blank the src, then set it again)
['cam','map'].forEach(id=>$(id).addEventListener('error',()=>setTimeout(()=>{if(S.running){const u=`http://${host}:${id=='cam'?8080:8081}/`;$(id).src='';$(id).src=u}},2000)));
function poll(){fetch('/state').then(r=>r.json()).then(s=>{S=s;$('conn').className='dot ok';
 const m=s.mode;$('mode').textContent=m;$('mode').className='badge '+m;
 $('step').textContent=s.nav.step?('Step '+s.nav.step.replace(/_/g,' ')):'';
 if(s.running!==shown){shown=s.running;$('cam').src=s.running?`http://${host}:8080/`:'';$('map').src=s.running?`http://${host}:8081/`:'';
  $('camoff').style.display=$('mapoff').style.display=s.running?'none':'';$('cam').style.display=$('map').style.display=s.running?'block':'none'}
 $('sensors').textContent=s.running?'Stop sensors':'Start sensors';$('sensors').className='big'+(s.running?' warn':'');
 $('gobtn').disabled=!s.ready;$('gobtn').textContent=s.enabled?'PAUSE':'GO autonomous';$('gobtn').className='big '+(s.enabled?'pause':'go');
 $('runhint').textContent=!s.running?'Start the sensors: the rover holds still (paused) until GO.':!s.ready?'Starting… gyro calibrating and LiDAR learning its own body (~30 s). Do not touch the rover.':s.enabled?'Autonomous. PAUSE (or Space) to take over.':'Paused: drive by hand, or GO.';
 document.querySelectorAll('.pad button').forEach(b=>b.disabled=!!s.enabled);
 const n=s.nav;$('plan').textContent=n.state?`${n.state} · ${n.action}`:'-';$('why').textContent=n.reason||'-';
 $('yaw').textContent=n.yaw||'-';$('pose').textContent=n.pose?n.pose.replace(',',' , ')+' m':'-';$('bkt').textContent=s.bucket||'-';
 $('camst').textContent=n.camera=='on'?'mapping':n.camera=='warming'?'warming up (exposure settling, gyro calibrating): not mapping yet':'-';
 const t=s.tof;$('tof').textContent=t==null?'-':t=='inf'?'no echo':(t*100).toFixed(1)+' cm';
 const pct=t==null?0:t=='inf'?100:Math.min(100,t/0.6*100);$('tofbar').style.width=pct+'%';$('tofbar').style.background=(t=='inf'||t>0.34)?'var(--red)':'var(--green)';
}).catch(()=>{$('conn').className='dot'})}
setInterval(poll,500);poll();
</script></body></html>"""


def make_handler(ros):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get('Content-Length') or 0)
            raw = self.rfile.read(n) if n else b''
            return json.loads(raw) if raw else {}

        def _state(self):
            now = time.monotonic()
            st = ros.state
            running = stack_running()
            nav = st['nav'] if now - st['nav_at'] < 2.0 else {}
            # ready: the navigator past its gyro / self-mask wait
            ready = running and nav.get('starting') == 'False'
            if not running:
                mode = 'OFF'
            elif not ready:
                mode = 'STARTING'
            elif nav.get('step') == 'DONE':
                mode = 'DONE'
            else:
                mode = 'AUTONOMOUS' if st['enabled'] else 'PAUSED'
            tof = st['tof'] if now - st['tof_at'] < 1.0 else None
            if tof is not None and not math.isfinite(tof):
                tof = 'inf'
            return {'running': running, 'ready': ready, 'mode': mode, 'enabled': st['enabled'],
                    'nav': nav, 'tof': tof,
                    'bucket': st['bucket'] if now - st['bucket_at'] < 2.0 else ''}

        def do_GET(self):
            if self.path == '/state':
                return self._json(self._state())
            if self.path == '/settings':
                return self._json(load_settings())
            body = PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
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
                return self._json({'ok': True, 'msg': 'STOP ALL: paused, wheels stopped, bucket stopped'})
            if p in ('/stack/start', '/stack/restart'):
                if p == '/stack/restart' and stack_running():
                    ros.stop_all()
                    run_script('stop')
                    for _ in range(60):                # wait for the old stack to go
                        time.sleep(0.5)
                        if not stack_running():
                            break
                if stack_running():
                    return self._json({'ok': False, 'msg': 'sensors already running'})
                ros.state['enabled'] = False
                name = start_stack(load_settings())
                return self._json({'ok': True, 'msg': f'starting sensors ({name}), paused'})
            if p == '/stack/stop':
                ros.stop_all()
                run_script('stop')
                return self._json({'ok': True, 'msg': 'stopping sensors, motors and bucket'})
            if p == '/auto/go':
                if not self._state()['ready']:
                    return self._json({'ok': False, 'msg': 'not ready: start the sensors and wait for PAUSED'})
                ros.set_enabled(True)
                return self._json({'ok': True, 'msg': 'autonomous: GO'})
            if p == '/auto/pause':
                ros.set_enabled(False)
                return self._json({'ok': True, 'msg': 'paused'})
            if p == '/drive':
                if ros.state['enabled']:
                    return self._json({'ok': False, 'msg': 'PAUSE autonomy to drive by hand'})
                if not stack_running():
                    return self._json({'ok': False, 'msg': 'start the sensors first (the motor driver runs with them)'})
                try:
                    v = max(-0.25, min(0.25, float(data.get('v', 0.0))))
                    w = max(-1.0, min(1.0, float(data.get('w', 0.0))))
                except (TypeError, ValueError):
                    return self._json({'ok': False, 'msg': 'bad drive values'}, 400)
                ros.drive, ros.drive_at = (v, w), time.monotonic()
                return self._json({'ok': True})
            if p == '/bucket':
                cmd = str(data.get('cmd', '')).upper()
                if cmd not in ('EXCAVATE', 'DUMP', 'IDLE', 'STOP', 'RELAX'):
                    return self._json({'ok': False, 'msg': f'unknown bucket command {cmd}'}, 400)
                if not stack_running():
                    return self._json({'ok': False, 'msg': 'start the sensors first (the bucket runs with them)'})
                ros.bucket.publish(String(data=cmd))
                return self._json({'ok': True, 'msg': f'bucket: {cmd}'})
            if p == '/settings':
                s = load_settings()
                try:
                    for k, v in data.items():
                        if k in DEFAULTS:
                            s[k] = type(DEFAULTS[k])(v)
                    from rover_obstacle_avoidance.mission import parse
                    if not parse(s['mission_steps']):
                        raise ValueError('the mission has no steps')
                except (ValueError, TypeError) as err:
                    return self._json({'ok': False, 'msg': f'not saved: {err}'})
                os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
                with open(SETTINGS, 'w') as f:
                    json.dump(s, f, indent=1)
                return self._json({'ok': True, 'msg': 'saved: used when the sensors start'})
            return self._json({'ok': False, 'msg': 'unknown'}, 404)
    return Handler


def main():
    ros = Ros()
    port = 8095
    print(f'rover dashboard on http://0.0.0.0:{port}/', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), make_handler(ros)).serve_forever()


if __name__ == '__main__':
    main()
