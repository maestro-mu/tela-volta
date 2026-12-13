import array
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
scope = sys.argv[2]
expected = json.loads(Path(sys.argv[3]).read_text())['media'][0] if scope == 't2va' else None
records = []
for repeat in [1, 2]:
    path = root / (scope + '-full-run' + str(repeat) + '.mp4')
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', path]))
    streams = [{key: stream[key] for key in ['codec_type', 'codec_name', 'width', 'height', 'nb_frames',
               'r_frame_rate', 'sample_rate', 'channels', 'duration'] if key in stream} for stream in probe['streams']]
    video = next(stream for stream in probe['streams'] if stream['codec_type'] == 'video')
    if [video['width'], video['height']] != [640, 1152]:
        raise RuntimeError('unexpected production resolution')
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '1', '-i', path, '-map', '0:v:0',
                                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    frame_bytes = video['width'] * video['height'] * 3
    combined = hashlib.sha256()
    frames = []
    nonblank = True
    while True:
        data = process.stdout.read(frame_bytes)
        if not data:
            break
        while len(data) < frame_bytes:
            chunk = process.stdout.read(frame_bytes - len(data))
            if not chunk:
                raise RuntimeError('partial RGB frame')
            data += chunk
        combined.update(data)
        frames.append(hashlib.sha256(data).hexdigest())
        nonblank = nonblank and data.count(data[:1]) != len(data)
    if process.wait() or len(frames) != 141 or not nonblank:
        raise RuntimeError('video decode/frame count/nonblank gate failed')
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:a:0',
                                   '-f', 'f32le', '-acodec', 'pcm_f32le', '-'])
    samples = array.array('f', pcm)
    if not samples or not all(map(math.isfinite, samples)):
        raise RuntimeError('audio is empty or nonfinite')
    record = {'repeat': repeat, 'path': str(path), 'bytes': path.stat().st_size,
              'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'streams': streams,
              'rgb24_sha256': combined.hexdigest(), 'frame_count': len(frames), 'frame_sha256': frames,
              'every_frame_nonblank': nonblank, 'moving': len(set(frames)) > 1,
              'pcm_f32le_sha256': hashlib.sha256(pcm).hexdigest(), 'pcm_floats': len(samples), 'pcm_finite': True,
              'pcm_peak': max(map(abs, samples)), 'pcm_rms': math.sqrt(sum(s * s for s in samples) / len(samples))}
    keys = ['file_sha256', 'rgb24_sha256', 'frame_count', 'frame_sha256', 'pcm_f32le_sha256', 'pcm_floats']
    if expected is not None:
        record['baseline_comparison'] = {key: record[key] == expected[key] for key in keys}
        if not all(record['baseline_comparison'].values()):
            raise RuntimeError('T2VA saved baseline mismatch')
    if records and any(records[0][key] != record[key] for key in keys):
        raise RuntimeError('repeat media mismatch')
    records.append(record)
result = {'scope': scope, 'media': records, 'repeat_bit_exact': True,
          'saved_baseline_bit_exact': True if expected else None,
          'pcm_boundary': 'decoded AAC from emitted MP4; native pre-codec PCM hashes are in decoder logs',
          'owner_full_playback_and_listening_approval': 'PENDING'}
(root / (scope + '-media-comparison.json')).write_text(json.dumps(result, indent=2) + '\n')
print(scope + ': both 141-frame RGB sequences, decoded PCM and MP4 bytes are identical' +
      (' to the saved T2VA baseline' if expected else ' across repeats'))
