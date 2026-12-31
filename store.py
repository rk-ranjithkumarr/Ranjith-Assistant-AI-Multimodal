import sqlite3, time
from contextlib import closing
import numpy as np

class Store:
    def __init__(self, path):
        self.path = str(path)
        self.q("CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY, name TEXT, vec BLOB, ts REAL)")
        self.q("CREATE TABLE IF NOT EXISTS log(op TEXT, ms REAL, detail TEXT, ts REAL)")

    def q(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as c, c:
            return c.execute(sql, args).fetchall()

    def add(self, id, name, vec):
        self.q("INSERT INTO images VALUES(?,?,?,?)", (id, name, vec.tobytes(), time.time()))

    def log(self, op, ms, detail=""):
        self.q("INSERT INTO log VALUES(?,?,?,?)", (op, ms, detail[:200], time.time()))

    def search(self, vec, k=8, exclude=None):
        rows = [r for r in self.q("SELECT id,name,vec FROM images") if r[0] != exclude]
        if not rows:
            return []
        m = np.stack([np.frombuffer(r[2], "float32") for r in rows])
        try:
            import faiss
            index = faiss.IndexFlatIP(m.shape[1]); index.add(m)
            s, i = index.search(vec[None], min(k, len(rows)))
            hits = zip(i[0], s[0])
        except ImportError:
            s = m @ vec
            hits = [(i, s[i]) for i in np.argsort(-s)[:k]]
        return [{"id": rows[i][0], "name": rows[i][1], "score": round(float(x), 4)} for i, x in hits]

    def stats(self):
        return {"images": self.q("SELECT COUNT(*) FROM images")[0][0],
                "operations": [{"op": o, "count": n, "avg_ms": round(a)} for o, n, a in
                               self.q("SELECT op,COUNT(*),AVG(ms) FROM log GROUP BY op")],
                "recent": [{"op": o, "detail": d} for o, d in self.q("SELECT op,detail FROM log ORDER BY ts DESC LIMIT 10")]}
