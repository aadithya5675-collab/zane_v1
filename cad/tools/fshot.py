"""Save a Fusion screenshot: python fshot.py <out.png> [direction] [width] [height]"""
import base64
import json
import sys

import fusion_mcp

out = sys.argv[1]
direction = sys.argv[2] if len(sys.argv) > 2 else 'iso-top-right'
width = int(sys.argv[3]) if len(sys.argv) > 3 else 1400
height = int(sys.argv[4]) if len(sys.argv) > 4 else 900
reply = fusion_mcp.rpc('tools/call', {'name': 'fusion_mcp_read', 'arguments': {
    'queryType': 'screenshot', 'direction': direction, 'width': width,
    'height': height, 'transparentBackground': False}})
for item in reply['result'].get('content', []):
    if item.get('type') == 'image':
        open(out, 'wb').write(base64.b64decode(item['data']))
        print('saved', out)
        break
    if item.get('type') == 'text':
        try:
            data = json.loads(item['text'])
        except ValueError:
            print(item['text'][:500])
            continue
        b64 = data.get('base64Data') or data.get('image', {}).get('base64Data')
        if b64:
            open(out, 'wb').write(base64.b64decode(b64))
            print('saved', out)
            break
        print(str(data)[:800])
