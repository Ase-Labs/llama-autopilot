#!/usr/bin/env python3
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
    print('llama.cpp fake delayed build 10001'); sys.exit(0)
if '--help' in args:
    print('''--flash-attn\n--cache-type-k\n--cache-type-v\n--tensor-split\n--main-gpu\n--threads\n--threads-batch\n--batch-size\n--ubatch-size\n--parallel\n--spec-type\n--spec-draft-n-max\n--no-kv-offload\n--host\n--port\n--alias\n--jinja'''); sys.exit(0)
def val(*names, default=None):
    for n in names:
        if n in args:
            i=args.index(n)
            if i+1<len(args): return args[i+1]
    return default
port=int(val('--port',default='19080'))
ready_at=time.time()+1.6
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def send_json(self, code, obj):
        body=json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path in ('/health','/v1/health'):
            if time.time() < ready_at:
                self.send_json(503, {'error':{'code':503,'message':'Loading model','type':'unavailable_error'}})
            else:
                self.send_json(200, {'status':'ok'})
            return
        if self.path.startswith('/v1/models'):
            meta = None if time.time() < ready_at else {'n_ctx_train':32768}
            self.send_json(200, {'object':'list','data':[{'id':'Fake-MTP','object':'model','meta':meta}]})
            return
        self.send_json(404, {'error':'not found'})
    def do_POST(self):
        n=int(self.headers.get('content-length','0')); self.rfile.read(n)
        if time.time() < ready_at:
            self.send_json(503, {'error':{'code':503,'message':'Loading model','type':'unavailable_error'}}); return
        self.send_json(200, {'choices':[{'message':{'content':'ok'}}], 'timings':{'predicted_per_second':24.5,'prompt_per_second':120.0,'predicted_n':64}})
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('HTTP socket bound while model is still loading', flush=True)
httpd.serve_forever()
