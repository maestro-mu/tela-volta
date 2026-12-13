from pathlib import Path
import subprocess
import sys
import time

work=Path('/home/mune/tela-phase3b3-3')
checkpoint,request,output,models=map(Path,sys.argv[1:])
started=time.monotonic()
subprocess.run([str(work/'build-sm70/test_volta_ref2va_request'),str(checkpoint),str(request),str(output),'eight'],check=True)
dit_finished=time.monotonic()
subprocess.run([str(work/'decode'),str(models),str(output/'result'),str(output/'native.mp4')],check=True)
print('fixed_request_dit_process_s=',dit_finished-started,'decode_process_s=',time.monotonic()-dit_finished,
      'fixed_request_total_s=',time.monotonic()-started,flush=True)
