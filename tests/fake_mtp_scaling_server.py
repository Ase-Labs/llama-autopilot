#!/usr/bin/env python3
import json,sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp fake mtp scaling build 13000'); sys.exit(0)
if '--help' in args:
 print('''--flash-attn\n--cache-type-k\n--cache-type-v\n--tensor-split\n--main-gpu\n--threads\n--threads-batch\n--batch-size\n--ubatch-size\n--parallel\n--spec-type\n--spec-draft-n-max\n--spec-draft-p-min\n--no-kv-offload\n--host\n--port\n--alias\n--jinja'''); sys.exit(0)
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
pmin=float(val('--spec-draft-p-min',default='0') or 0)
score=16.0
score += {256:0.3,512:0.0,768:-0.3,1024:-0.5}.get(ub,0.0)
if split.startswith('0.520'): score += 0.2
score += {1:8.0,2:13.0,3:16.0,4:18.0,5:17.0,6:17.5,8:18.0,12:17.0,16:15.0}.get(mtp,0.0)
if pmin >= 0.79 and mtp == 8: score += 5.0
elif pmin >= 0.79 and mtp == 12: score += 4.0
elif pmin >= 0.79 and mtp == 16: score += 2.0
elif pmin >= 0.49 and mtp >= 6: score += 1.0
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_GET(self):
  if self.path in ('/health','/v1/health'):
   b=json.dumps({'status':'ok'}).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b); return
  self.send_response(404); self.end_headers()
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); self.rfile.read(n)
  body=json.dumps({'choices':[{'message':{'content':'stable-output'}}], 'timings':{'predicted_per_second':score,'prompt_per_second':123.0,'predicted_n':64}}).encode()
  self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('server is listening', flush=True)
httpd.serve_forever()
