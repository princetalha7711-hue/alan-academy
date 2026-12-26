import json, http.server
NS = {'__name__': '__main__'}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        NS.update(d.get('globals', {}))
        import ast
        src = d['code']
        try:
            tree = ast.parse(src); val = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value); exec(compile(tree, '<s>', 'exec'), NS); val = eval(compile(last, '<s>', 'eval'), NS)
            else: exec(compile(tree, '<s>', 'exec'), NS)
            res = {'ok': True, 'val': val if isinstance(val, (str, int, float, bool, type(None))) else list(val) if isinstance(val, (tuple, list)) else str(val)}
        except Exception as e:
            res = {'ok': False, 'err': f'{type(e).__name__}: {e}'}
        b = json.dumps(res).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Access-Control-Allow-Origin','*'); self.end_headers(); self.wfile.write(b)
    def do_OPTIONS(self):
        self.send_response(200); self.send_header('Access-Control-Allow-Origin','*'); self.send_header('Access-Control-Allow-Headers','*'); self.end_headers()
http.server.ThreadingHTTPServer(('127.0.0.1', 8799), H).serve_forever()
