import fcntl
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

lock = open('/tmp/tela-volta-phase2a.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
try:
    for url in ['http://127.0.0.1:8188/prompt', 'http://127.0.0.1:8080/health']:
        with urllib.request.urlopen(url, timeout=5) as response:
            activity = json.load(response)
        print('activity', url, json.dumps(activity), flush=True)
        if activity.get('exec_info', {}).get('queue_remaining', 0) or activity.get('status', 'ok') != 'ok':
            raise RuntimeError('existing service is busy')
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader'], check=True)
    subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], check=True)
    result = subprocess.run(sys.argv[1:])
    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,utilization.gpu', '--format=csv,noheader'], check=True)
    raise SystemExit(result.returncode)
finally:
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
