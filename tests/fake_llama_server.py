#!/usr/bin/env python3
import json,sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp fake build 9999'); sys.exit(0)
if '--help' in args:
 print('''--flash-attn\n--cache-type-k\n--cache-type-v\n--tensor-split\n--main-gpu\n--threads\n--threads-batch\n--batch-size\n--ubatch-size\n--parallel\n--spec-type\n--spec-draft-n-max\n--no-kv-offload\n--host\n--port\n--alias\n--jinja'''); sys.exit(0)
def val(*names,default=None):
 for n in names:
  if n in args:
   i=args.index(n)
   if i+1<len(args): return args[i+1]
 return default
port=int(val('--port',default='19080'))
ub=int(val('-ub','--ubatch-size',default='512'))
split=val('--tensor-split',default='0.500,0.500')
mtp=int(val('--spec-draft-n-max','--spec-draft-n',default='0') or 0)
kv=val('-ctk','--cache-type-k',default='f16')
fa='--flash-attn' in args
score=20.0
score += {256:-1.0,512:0.0,768:3.0,1024:1.0}.get(ub,0.0)
if split.startswith('0.540'): score += 2.0
if split.startswith('0.460'): score -= 0.5
score += {1:1.0,2:4.0,3:2.0}.get(mtp,0.0)
if kv=='q8_0': score += 0.4
if not fa: score -= 2.0
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); self.rfile.read(n)
  body=json.dumps({'content':'ok','timings':{'predicted_per_second':score,'prompt_per_second':123.0,'predicted_n':64}}).encode()
  self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('server is listening', flush=True)
httpd.serve_forever()
