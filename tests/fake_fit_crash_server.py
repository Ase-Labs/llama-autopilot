#!/usr/bin/env python3
import json,sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp fake fit-crash build 10002'); raise SystemExit(0)
if '--help' in args:
 print('''--flash-attn
--cache-type-k
--cache-type-v
--tensor-split
--main-gpu
--threads
--threads-batch
--batch-size
--ubatch-size
--parallel
--host
--port
--alias
--jinja
--fit'''); raise SystemExit(0)
def val(name, default=None):
 if name in args:
  i=args.index(name)
  return args[i+1] if i+1<len(args) else default
 return default
if val('--fit','on') != 'off':
 print('common_init_result: fitting params to device memory ...', flush=True)
 raise SystemExit(42)
port=int(val('--port','19082'))
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); self.rfile.read(n)
  b=json.dumps({'content':'ok','timings':{'predicted_per_second':17.5,'prompt_per_second':99.0,'predicted_n':48}}).encode()
  self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
 def do_GET(self):
  if self.path == '/health':
   b=b'{"status":"ok"}'; self.send_response(200); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
  else: self.send_response(404); self.end_headers()
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('server is listening', flush=True)
httpd.serve_forever()
