#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/build"
TMP_DIR="$ROOT_DIR/tmp/smoke"

mkdir -p "$BUILD_DIR" "$TMP_DIR"

cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j

python3 - <<'PY'
import struct
from pathlib import Path
p=Path('tmp/smoke')
p.mkdir(parents=True, exist_ok=True)
base=[(0.0,0.0),(1.0,0.0),(0.0,1.0),(1.0,1.0),(2.0,2.0),(3.0,3.0),(2.0,3.0),(3.0,2.0)]
queries=[(0.1,0.2),(2.8,2.7)]
K=2

def sqdist(a,b):
    return sum((x-y)**2 for x,y in zip(a,b))

gt=[]
for q in queries:
    order=sorted(range(len(base)), key=lambda i: sqdist(q, base[i]))[:K]
    gt.append(order)

def write_fbin(path,vecs):
    with open(path,'wb') as f:
        f.write(struct.pack('II',len(vecs),len(vecs[0])))
        for v in vecs:
            f.write(struct.pack('f'*len(v),*v))

def write_ibin(path,rows):
    with open(path,'wb') as f:
        f.write(struct.pack('II',len(rows),len(rows[0])))
        for r in rows:
            f.write(struct.pack('I'*len(r),*r))

write_fbin(p/'base.fbin',base)
write_fbin(p/'query.fbin',queries)
write_ibin(p/'gt.ibin',gt)
print('Prepared smoke dataset under', p)
PY

"$BUILD_DIR/build_index" \
  --data "$TMP_DIR/base.fbin" \
  --output "$TMP_DIR/index.bin" \
  --R 4 --L 8 --alpha 1.2 --gamma 1.5

"$BUILD_DIR/search_index" \
  --index "$TMP_DIR/index.bin" \
  --data "$TMP_DIR/base.fbin" \
  --queries "$TMP_DIR/query.fbin" \
  --gt "$TMP_DIR/gt.ibin" \
  --K 2 --L 2,4,8
