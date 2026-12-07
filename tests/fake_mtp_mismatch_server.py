#!/usr/bin/env python3
import json,sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp fake mtp mismatch build 13001'); raise SystemExit(0)
if '--help' in args:
 print('''--flash-attn\n--cache-type-k\n--cache-type-v\n--tensor-split\n--main-gpu\n--threads\n--threads-batch\n--batch-size\n--ubatch-size\n--parallel\n--spec-type\n--spec-draft-n-max\n--host\n--port\n--alias\n--jinja'''); raise SystemExit(0)
def val(*names,default=None):
 for n in names:
  if n in args:
   i=args.index(n)
   if i+1<len(args): return args[i+1]
 return default
port=int(val('--port',default='19080'))
mtp=int(val('--spec-draft-n-max','--spec-draft-n',default='0') or 0)
score=40.0 if mtp else 16.0
text='CHANGED-BY-MTP' if mtp else 'BASELINE-STABLE'
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def do_GET(self):
  if self.path in ('/health','/v1/health'):
   b=b'{"status":"ok"}'; self.send_response(200); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b); return
  self.send_response(404); self.end_headers()
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); self.rfile.read(n)
  body=json.dumps({'choices':[{'message':{'content':text}}], 'timings':{'predicted_per_second':score,'prompt_per_second':100.0,'predicted_n':64}}).encode()
  self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
ThreadingHTTPServer(('127.0.0.1',port),H).serve_forever()
