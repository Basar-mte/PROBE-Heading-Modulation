"""Extract only the IMU and ground-truth CSV files from locally downloaded EuRoC room archives
(data/euroc/vicon_room1.zip, vicon_room2.zip, machine_hall.zip; any *.zip directly in data/euroc), without unpacking images.
Writes data/euroc/<sequence>/{imu0.csv, groundtruth.csv}. Usage: python experiments/euroc_extract_local.py"""
import os, glob, zipfile, shutil, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "data", "euroc")
WANT = {"mav0/imu0/data.csv": "imu0.csv", "mav0/state_groundtruth_estimate0/data.csv": "groundtruth.csv"}

if __name__ == "__main__":
    for room in sorted(glob.glob(os.path.join(OUT, "*.zip"))):
        with zipfile.ZipFile(room) as zr:
            for m in zr.infolist():
                if not (m.filename.endswith(".zip") and "/._" not in m.filename):
                    continue
                seq = os.path.splitext(os.path.basename(m.filename))[0]
                dest = os.path.join(OUT, seq)
                if all(os.path.exists(os.path.join(dest, v)) for v in WANT.values()):
                    print(seq, "already extracted"); continue
                os.makedirs(dest, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp:
                    inner = zr.extract(m, tmp)                    # the sequence zip (images included), temporary
                    with zipfile.ZipFile(inner) as zi:
                        for mi in zi.infolist():
                            for k, v in WANT.items():
                                if mi.filename.endswith(k):
                                    open(os.path.join(dest, v), "wb").write(zi.read(mi))
                                    print(f"{seq}: {k} -> {v} ({mi.file_size / 1e6:.1f} MB)")
    print("done; sequences:", sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d))))
