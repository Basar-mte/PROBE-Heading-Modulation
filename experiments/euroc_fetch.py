"""Fetch the IMU and ground-truth CSV files of EuRoC MAV sequences from the ETH Research Collection
(doi:10.3929/ethz-b-000690084) without downloading the whole multi-GB room archive.

The room archive (vicon_room1.zip) stores one deflated zip per sequence. We read the archive's central directory with a
few small range requests, then stream ONLY the byte range of one sequence's member, inflating it on the fly to a local
inner zip, from which the two CSV files are extracted. The download resumes after interruptions.
Usage: python experiments/euroc_fetch.py [sequence ...]     (default: V1_02_medium, the smallest)
Writes data/euroc/<sequence>/{imu0.csv, groundtruth.csv}."""
import os, io, sys, time, zlib, struct, zipfile, tempfile, urllib.request, urllib.error

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "euroc")
ROOMS = {
    "V1": "https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content",
    "V2": "https://www.research-collection.ethz.ch/server/api/core/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/content",
}
WANT = {"mav0/imu0/data.csv": "imu0.csv", "mav0/state_groundtruth_estimate0/data.csv": "groundtruth.csv"}
UA = {"User-Agent": "Mozilla/5.0"}


def get(url, rng, stream=False, timeout=300):
    wait = 30
    for attempt in range(15):
        time.sleep(1.0)
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": rng}), timeout=timeout)
            return r if stream else (r.read(), r.headers)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After")
                w = int(ra) if ra and ra.isdigit() else wait
                print(f"  HTTP {e.code}; waiting {w}s", flush=True)
                time.sleep(w); wait = min(2 * wait, 600)
                continue
            raise
        except Exception as e:
            print(f"  {e!r}; retrying in {wait}s", flush=True)
            time.sleep(wait); wait = min(2 * wait, 600)
    raise RuntimeError("too many failures")


class Remote(io.RawIOBase):
    """Small seekable remote file, enough for zipfile to read the central directory (few requests)."""

    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        _, h = get(url, "bytes=0-0")
        self.size = int(h["Content-Range"].split("/")[1])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        key = (self.pos, n)
        if key not in self.cache:
            self.cache[key] = get(self.url, f"bytes={self.pos}-{self.pos + n - 1}")[0]
        data = self.cache[key]
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(seq):
    dest = os.path.join(OUT, seq)
    if all(os.path.exists(os.path.join(dest, v)) for v in WANT.values()):
        print(seq, "already present"); return
    url = ROOMS[seq[:2]]
    z = zipfile.ZipFile(Remote(url))
    info = [i for i in z.infolist() if i.filename.endswith(f"{seq}/{seq}.zip")][0]
    # local header -> start of the member's data
    hdr, _ = get(url, f"bytes={info.header_offset}-{info.header_offset + 29}")
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + nlen + elen
    end = start + info.compress_size
    os.makedirs(dest, exist_ok=True)
    tmpd = os.path.join(tempfile.gettempdir(), "probe_euroc")      # large temporary files outside the synced project folder
    os.makedirs(tmpd, exist_ok=True)
    part = os.path.join(tmpd, seq + ".zip.part")
    inner = os.path.join(tmpd, seq + ".zip")
    print(f"{seq}: streaming {info.compress_size / 1e6:.0f} MB (compressed) of {info.file_size / 1e6:.0f} MB", flush=True)
    # stream the compressed bytes to disk with resume, then inflate
    comp = part + ".deflate"
    have = os.path.getsize(comp) if os.path.exists(comp) else 0
    t0 = time.time()
    while have < info.compress_size:
        r = get(url, f"bytes={start + have}-{end - 1}", stream=True, timeout=600)
        with open(comp, "ab") as fo:
            try:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fo.write(chunk); have += len(chunk)
                    if have % (50 << 20) < (1 << 20):
                        print(f"  {have / 1e6:.0f}/{info.compress_size / 1e6:.0f} MB  {have / 1e6 / max(time.time() - t0, 1):.1f} MB/s", flush=True)
            except Exception as e:
                print(f"  interrupted at {have / 1e6:.0f} MB: {e!r}; resuming", flush=True)
    d = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    with open(comp, "rb") as fi, open(part, "wb") as fo:
        while True:
            c = fi.read(1 << 22)
            if not c:
                break
            fo.write(d.decompress(c) if d else c)
        if d:
            fo.write(d.flush())
    os.replace(part, inner)
    with zipfile.ZipFile(inner) as zi:
        for m in zi.infolist():
            for k, v in WANT.items():
                if m.filename.endswith(k):
                    open(os.path.join(dest, v), "wb").write(zi.read(m))
                    print(f"  {seq}: {k} -> {v} ({m.file_size / 1e6:.1f} MB)", flush=True)
    os.remove(inner); os.remove(comp)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for seq in (sys.argv[1:] or ["V1_02_medium"]):
        fetch(seq)
