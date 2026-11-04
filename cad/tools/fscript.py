"""Run a Fusion API script file through the Fusion MCP server.

    python fscript.py <script.py> [--ro] [--out file.txt]

Prints the script's output (its print() text) and any error.
"""
import json
import sys

import fusion_mcp

path = sys.argv[1]
read_only = '--ro' in sys.argv
out = None
if '--out' in sys.argv:
    out = sys.argv[sys.argv.index('--out') + 1]
with open(path, encoding='utf-8-sig') as handle:
    source = handle.read()
# '#INCLUDE file.py' pulls a shared preamble in (scripts run as one string)
import os as _os
lines_in = []
for line in source.splitlines():
    if line.startswith('#INCLUDE '):
        inc = _os.path.join(_os.path.dirname(_os.path.abspath(path)), line.split()[1])
        with open(inc, encoding='utf-8-sig') as handle:
            lines_in.append(handle.read())
    else:
        lines_in.append(line)
source = '\n'.join(lines_in)
obj = {'script': source}
if read_only:
    obj['readOnly'] = True
reply = fusion_mcp.rpc('tools/call', {'name': 'fusion_mcp_execute',
                                      'arguments': {'featureType': 'script',
                                                    'object': obj}})
lines = []
failed = False
if 'result' not in reply:
    lines.append(json.dumps(reply, indent=1))
    failed = True
else:
    for item in reply['result'].get('content', []):
        if item.get('type') != 'text':
            lines.append(json.dumps(item)[:1000])
            continue
        text = item['text']
        try:
            data = json.loads(text)
        except ValueError:
            lines.append(text)
            continue
        if isinstance(data, dict):
            if data.get('message'):
                lines.append(str(data['message']))
            for key in ('error', 'errorMessage', 'traceback', 'details'):
                if data.get(key):
                    lines.append(f'{key.upper()}: {data[key]}')
                    failed = True
            if data.get('success') is False:
                failed = True
        else:
            lines.append(text)
    failed = failed or bool(reply['result'].get('isError'))
text = '\n'.join(lines)
if out:
    with open(out, 'w', encoding='utf-8') as handle:
        handle.write(text)
    print(f'{len(text.splitlines())} lines -> {out}' + ('  (FAILED)' if failed else ''))
else:
    sys.stdout.reconfigure(encoding='utf-8')
    print(text)
sys.exit(2 if failed else 0)
