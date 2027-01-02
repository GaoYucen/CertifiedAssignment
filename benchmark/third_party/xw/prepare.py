from pathlib import Path
import json,hashlib
d=Path(__file__).resolve().parent
for name,sha in json.loads((d/'pins.json').read_text()).items():
    b=(d/'source'/name).read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==sha
    b=b.replace(b'static inline void for_each_neighbor_CSR',b'template<class Fn> static inline void for_each_neighbor_CSR').replace(b'const auto& fn)',b'const Fn& fn)')
    (d/name).write_bytes(b)
