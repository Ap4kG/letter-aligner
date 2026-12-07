import json
import os
import sys

manifest, featdir = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
feats = {f[:-4] for f in os.listdir(featdir) if f.endswith(".npy")}
missing = [r for r in rows if r["id"] not in feats]
print("rows", len(rows), "feats", len(feats), "missing", len(missing))
for r in missing[:10]:
    print(ascii(r["id"]), "|", ascii(r["wav"]))
