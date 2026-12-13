from pathlib import Path
import subprocess
work=Path('/home/mune/tela-phase3b3-3')
source=work/'source/native'
build=work/'build-sm70'
flags=['ccache','g++-14','-std=c++20','-O2','-DTELA_VOLTA_DENSE=1','-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-Wno-dangling-reference']
includes=['-I'+str(source/'tests'),'-I'+str(source/'src'),'-I'+str(source/'include'),'-I/usr/local/cuda-12.9/include']
libnames=['tela_volta_pipeline','tela_volta_text','tela_volta_codecs','tela_volta_dit','tela_volta_nn','tela_volta','tela_core']
libs=['-L'+str(build),'-Wl,--start-group',*['-l'+name for name in libnames],'-Wl,--end-group','-L/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-pthread','-ldl','-lrt']
text=(source/'src/models/h3/dit_io.cpp').read_text()
mutations={'carry':text.replace('rounded ? std::max(sigma, 1e-6f) : sigma','std::max(sigma, 1e-6f)'),
           'mapping':text.replace('layout.engine_row[segment.begin]','segment.begin')}
for name,body in mutations.items():
    path=work/('mutation-'+name+'.cpp');path.write_text(body)
    subprocess.run(flags+includes+[str(source/'tests/volta/ref2va.cpp'),str(path)]+libs+['-o',str(work/('mutation-'+name))],check=True)
oldlibs=['-L/home/mune/tela-phase3b3-2/build-sm70','-Wl,--start-group',*['-l'+name for name in libnames],'-Wl,--end-group','-L/usr/local/cuda-12.9/lib64','-lcudart','-lcublasLt','-pthread','-ldl','-lrt']
subprocess.run(flags+includes+[str(source/'tests/volta/contract.cpp')]+oldlibs+['-o',str(work/'contract-before')],check=True)
code=subprocess.run([str(work/'contract-before')]).returncode
print('old production contract result',code,flush=True)
if code==0: raise RuntimeError('reference regression did not reject old production')
