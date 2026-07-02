from pathlib import Path
import os
import time
import numpy as np

root = Path('/home/xinghongjie/lej/DeepMIL-master')
pairs = [
    (
        root / 'dataset/features/UCF_Train_ten_crop_i3d',
        root / 'dataset/features/UCF_Train_i3d_avg',
        root / 'list/ucf-i3d.list',
        root / 'list/ucf-i3d-avg.list',
    ),
    (
        root / 'dataset/features/UCF_Test_ten_i3d',
        root / 'dataset/features/UCF_Test_i3d_avg',
        root / 'list/ucf-i3d-test.list',
        root / 'list/ucf-i3d-test-avg.list',
    ),
]

def valid_avg(path):
    if not path.exists():
        return False
    try:
        arr = np.load(path, mmap_mode='r')
        return arr.ndim == 2 and arr.shape[-1] == 2048
    except Exception:
        return False

def convert(src, dst, chunk=2048):
    arr = np.load(src, mmap_mode='r')
    if arr.ndim == 2:
        if arr.shape[-1] != 2048:
            raise RuntimeError(f'unexpected 2D dim: {src} {arr.shape}')
        tmp = dst.with_name(dst.name + '.tmp.npy')
        np.save(tmp, np.asarray(arr, dtype=np.float32))
        os.replace(tmp, dst)
        return arr.shape

    if arr.ndim != 3 or arr.shape[1] != 10 or arr.shape[2] != 2048:
        raise RuntimeError(f'unexpected feature shape: {src} {arr.shape}')

    tmp = dst.with_name(dst.name + '.tmp.npy')
    if tmp.exists():
        tmp.unlink()
    out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(arr.shape[0], arr.shape[2]))
    for start in range(0, arr.shape[0], chunk):
        end = min(start + chunk, arr.shape[0])
        out[start:end] = np.asarray(arr[start:end], dtype=np.float32).mean(axis=1)
        if arr.shape[0] >= 20000 and (end == arr.shape[0] or end % (chunk * 8) == 0):
            print(f'    chunk {end}/{arr.shape[0]} for {src.name}', flush=True)
    del out
    os.replace(tmp, dst)
    return arr.shape

for src_dir, dst_dir, old_list, new_list in pairs:
    split_start = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    paths = [line.strip() for line in old_list.read_text().splitlines() if line.strip()]
    new_lines = []
    converted = 0
    reused = 0
    print(f'processing {old_list.relative_to(root)} -> {new_list.relative_to(root)} ({len(paths)} files)', flush=True)

    for i, old_path_text in enumerate(paths, 1):
        src = root / old_path_text if not old_path_text.startswith('/') else Path(old_path_text)
        dst = dst_dir / src.name
        if valid_avg(dst):
            reused += 1
        else:
            shape = convert(src, dst)
            converted += 1
            print(f'  converted {i}/{len(paths)} {src.name} shape={shape}', flush=True)
        new_lines.append(str(dst.relative_to(root)))
        if i % 100 == 0 or i == len(paths):
            elapsed = time.time() - split_start
            print(f'  progress {i}/{len(paths)} converted={converted} reused={reused} elapsed={elapsed:.1f}s', flush=True)

    new_list.write_text('\n'.join(new_lines) + '\n')
    print(f'saved {new_list.relative_to(root)} converted={converted} reused={reused}', flush=True)

print('offline averaging finished', flush=True)
