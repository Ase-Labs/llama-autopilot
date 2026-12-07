#!/usr/bin/env python3
import json,sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp fake capacity build 13101'); sys.exit(0)
if '--help' in args:
 print('''--flash-attn [on|off|auto]\n--cache-type-k\n--cache-type-v\n--tensor-split\n--main-gpu\n--threads\n--threads-batch\n--batch-size\n--ubatch-size\n--parallel\n--n-cpu-moe\n--host\n--port\n--alias\n--jinja'''); sys.exit(0)
def val(*names,default=None):
 for n in names:
  if n in args:
   i=args.index(n)
   if i+1<len(args): return args[i+1]
 return default
port=int(val('--port',default='19080'))
nc=int(val('--n-cpu-moe','-ncmoe',default='20') or 20)
ub=int(val('-ub','--ubatch-size',default='512') or 512)
# Simuliert das reale 122B-Problem: heuristischer 20-Layer-Sockel stirbt beim Laden.
if nc < 22 and ub > 256:
 print('loading model', flush=True)
 print('llama-server was terminated during loading', flush=True)
 sys.exit(137)
score=18.0 + max(0, 24-nc)*0.6 + ({128:-0.2,192:0.3,256:0.5,384:0.1,512:0.0}.get(ub,0.0))
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_GET(self):
  if self.path in ('/health','/v1/health'):
   b=json.dumps({'status':'ok'}).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b); return
  self.send_response(404); self.end_headers()
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); self.rfile.read(n)
  body=json.dumps({'choices':[{'message':{'content':'stable-capacity-output'}}], 'timings':{'predicted_per_second':score,'prompt_per_second':80.0,'predicted_n':64}}).encode()
  self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('server is listening', flush=True)
httpd.serve_forever()
