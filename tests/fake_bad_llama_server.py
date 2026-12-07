#!/usr/bin/env python3
import sys
args=sys.argv[1:]
if '--version' in args:
    print('llama.cpp fake bad CUDA build 10001')
    raise SystemExit(0)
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
--jinja''')
    raise SystemExit(0)
print('ggml_cuda_init: found 2 CUDA devices', flush=True)
print('CUDA error: the provided PTX was compiled with an unsupported toolchain.', flush=True)
print(r'D:\a\llama.cpp\llama.cpp\ggml\src\ggml-cuda\ggml-cuda.cu:104: CUDA error', flush=True)
raise SystemExit(1)
