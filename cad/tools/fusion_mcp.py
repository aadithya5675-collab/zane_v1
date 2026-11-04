"""Minimal MCP (Streamable HTTP) client for Fusion's local MCP server.

    python fusion_mcp.py list
    python fusion_mcp.py call <tool> '<json arguments>'
    python fusion_mcp.py call <tool> @args.json
"""
import json
import sys
import urllib.request

URL = 'http://127.0.0.1:27182/mcp'
SESSION_FILE = __file__ + '.session'


def _post(payload, session=None):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URL, data=data, method='POST')
    req.add_header('Content-Type', 'application/json')
    req.add_header('Accept', 'application/json, text/event-stream')
    if session:
        req.add_header('Mcp-Session-Id', session)
    with urllib.request.urlopen(req, timeout=600) as resp:
        sid = resp.headers.get('Mcp-Session-Id')
        ctype = resp.headers.get('Content-Type', '')
        body = resp.read().decode('utf-8', 'replace')
    if not body.strip():
        return sid, None
    if 'text/event-stream' in ctype:
        messages = []
        for line in body.splitlines():
            if line.startswith('data:'):
                chunk = line[5:].strip()
                if chunk:
                    messages.append(json.loads(chunk))
        result = [m for m in messages if 'id' in m]
        return sid, (result[-1] if result else messages[-1] if messages else None)
    return sid, json.loads(body)


def session():
    try:
        with open(SESSION_FILE) as f:
            sid = f.read().strip()
        if sid:
            return sid
    except OSError:
        pass
    sid, reply = _post({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
                        'params': {'protocolVersion': '2025-03-26',
                                   'capabilities': {},
                                   'clientInfo': {'name': 'zane-cad',
                                                  'version': '1.0'}}})
    _post({'jsonrpc': '2.0', 'method': 'notifications/initialized'}, sid)
    with open(SESSION_FILE, 'w') as f:
        f.write(sid or '')
    return sid


def rpc(method, params=None, retry=True):
    sid = session()
    try:
        _, reply = _post({'jsonrpc': '2.0', 'id': 2, 'method': method,
                          'params': params or {}}, sid)
    except urllib.error.HTTPError as err:
        if retry and err.code in (400, 404):
            open(SESSION_FILE, 'w').close()
            return rpc(method, params, retry=False)
        raise
    return reply


def main():
    cmd = sys.argv[1]
    if cmd == 'list':
        reply = rpc('tools/list')
        for tool in reply['result']['tools']:
            print('###', tool['name'])
            print(tool.get('description', '').strip()[:1500])
            print(json.dumps(tool.get('inputSchema', {}))[:1500])
            print()
    elif cmd == 'call':
        args = sys.argv[3] if len(sys.argv) > 3 else '{}'
        if args.startswith('@'):
            with open(args[1:], encoding='utf-8') as f:
                args = f.read()
        reply = rpc('tools/call', {'name': sys.argv[2],
                                   'arguments': json.loads(args)})
        if 'result' in reply:
            for item in reply['result'].get('content', []):
                if item.get('type') == 'text':
                    print(item['text'])
                else:
                    print(json.dumps(item)[:2000])
            if reply['result'].get('isError'):
                sys.exit(2)
        else:
            print(json.dumps(reply, indent=1))
            sys.exit(1)


if __name__ == '__main__':
    main()
