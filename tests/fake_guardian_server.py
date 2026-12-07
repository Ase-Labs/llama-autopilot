#!/usr/bin/env python3
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args=sys.argv[1:]
if '--version' in args:
 print('llama.cpp guardian fake 1'); sys.exit(0)
if '--help' in args:
 print('''--flash-attn on|off|auto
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
--jinja'''); sys.exit(0)
def val(name, default=None):
 if name in args:
  i=args.index(name)
  if i+1<len(args): return args[i+1]
 return default
port=int(val('--port','19080'))
class H(BaseHTTPRequestHandler):
 def log_message(self,*a): pass
 def _send(self,obj,code=200,ctype='application/json'):
  b=json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type',ctype); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
 def do_GET(self):
  if self.path in ('/health','/v1/health'): return self._send({'status':'ok'})
  if self.path=='/slots': return self._send([{'id':0,'n_ctx':32768,'is_processing':False}])
  return self._send({'ok':True})
 def do_POST(self):
  n=int(self.headers.get('content-length','0')); raw=self.rfile.read(n)
  try: data=json.loads(raw.decode()) if raw else {}
  except: data={}
  if self.path.endswith('/input_tokens'):
   msgs=data.get('messages') or []
   oversize=any(isinstance(m,dict) and 'oversize' in str(m.get('content','')) for m in msgs)
   return self._send({'object':'response.input_tokens','input_tokens':40000 if oversize else 12})
  if self.path=='/v1/chat/completions':
   mt=data.get('max_tokens', data.get('n_predict'))
   msgs=data.get('messages') or []
   wants_cut=any(isinstance(m,dict) and 'forcecut' in str(m.get('content','')) for m in msgs)
   has_prefill=bool(msgs and isinstance(msgs[-1],dict) and msgs[-1].get('role')=='assistant')
   if wants_cut and not has_prefill:
    return self._send({'id':'fake','object':'chat.completion','choices':[{'index':0,'finish_reason':'length','message':{'role':'assistant','content':'Teil eins '}}],
                       'truncated':True,'seen_max_tokens':mt,'usage':{'completion_tokens':2,'prompt_tokens':12,'total_tokens':14},
                       'timings':{'predicted_per_second':40.0,'prompt_per_second':100.0,'predicted_n':2}})
   if wants_cut and has_prefill:
    return self._send({'id':'fake2','object':'chat.completion','choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'Teil zwei.'}}],
                       'truncated':False,'seen_max_tokens':mt,'usage':{'completion_tokens':2,'prompt_tokens':14,'total_tokens':16},
                       'timings':{'predicted_per_second':41.0,'prompt_per_second':100.0,'predicted_n':2}})
   return self._send({'id':'fake','object':'chat.completion','choices':[{'index':0,'finish_reason':'stop','message':{'role':'assistant','content':'vollstaendig'}}],
                      'seen_max_tokens':mt,'usage':{'completion_tokens':7,'prompt_tokens':12,'total_tokens':19},
                      'timings':{'predicted_per_second':42.0,'prompt_per_second':100.0,'predicted_n':7}})
  return self._send({'content':'ok','stop_type':'eos','truncated':False,'timings':{'predicted_per_second':42.0,'predicted_n':7}})
httpd=ThreadingHTTPServer(('127.0.0.1',port),H)
print('server is listening',flush=True)
httpd.serve_forever()
