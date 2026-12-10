import json
import re
import subprocess
import sys


def select_stack(capability, requested='auto'):
    major, minor = map(int, capability.split('.'))
    if (major, minor) < (7, 0):
        raise ValueError(f'Unsupported CUDA capability: {capability}')
    if requested not in ('auto', 'cu118', 'cu128'):
        raise ValueError(f'Unknown stack: {requested}')
    stack = ('cu128' if major >= 10 else 'cu118') if requested == 'auto' else requested
    if major >= 10 and stack == 'cu118':
        raise ValueError('Blackwell requires the CUDA 12.8 stack.')
    if major > 12:
        raise ValueError(f'CUDA capability {capability} is not validated by these toolchains.')
    return dict(stack=stack, arch=capability, cuda='11.8.0' if stack == 'cu118' else '12.8.1',
                gcc='11' if stack == 'cu118' else '12')


def detect(requested='auto'):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total,driver_version',
                                    '--format=csv,noheader,nounits'], text=True).strip().splitlines()
    if not rows:
        raise RuntimeError('No NVIDIA GPU detected. Select a GPU runtime in Colab.')
    name, cap, memory, driver = (item.strip() for item in rows[0].split(','))
    if not re.fullmatch(r'\d+\.\d+', cap):
        raise RuntimeError(f'Cannot detect CUDA capability: {rows[0]}')
    return dict(name=name, memory_mib=int(memory), driver=driver, **select_stack(cap, requested))


if __name__ == '__main__':
    print(json.dumps(detect(sys.argv[1] if len(sys.argv) > 1 else 'auto')))
