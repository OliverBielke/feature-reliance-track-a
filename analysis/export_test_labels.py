"""Track A: write the test labels of every dataset (except ImageNet) to test_labels.npz, in the order of the test loaders.

`logging.track_test_probs=true` saves per-image probabilities but not the labels, and bootstrap_ci.py needs both.
No images, GPU or checkpoints are used: only the official label files are read, with the same order and the same split
code as data/computer_vision/*.py and data/medical_imaging/*.py. bootstrap_ci.py then checks the labels against every
saved test accuracy, so a wrong order cannot go unnoticed.

Run anywhere with internet, numpy, scipy, scikit-learn and medmnist (pip install medmnist; e.g. one cell of a Kaggle CPU notebook, Internet = on).
STL10 is streamed from a 2.6 GB archive but not stored. A dataset that fails is reported and can be retried alone:
    python export_test_labels.py [--datasets stl10 ...] [--out test_labels.npz]     (existing entries are kept)
"""
import argparse
import io
import os
import tarfile
import tempfile
import urllib.request
import zipfile

import numpy as np

VGG = "https://www.robots.ox.ac.uk/~vgg/data"
CALTECH = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"     # as in the *_multi notebooks
STL10 = "http://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"                           # as in torchvision
MEDMNIST = {"bloodmnist": "BloodMNIST", "dermamnist": "DermaMNIST", "retinamnist": "RetinaMNIST"}
EXPECTED_N = {"flowers102": 6149, "oxfordiiitpet": 3669, "stl10": 8000, "caltech101": 1302,
              "bloodmnist": 3421, "dermamnist": 2005, "retinamnist": 400}


def opened(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120)


def fetch(url):
    with opened(url) as r:
        return io.BytesIO(r.read())


def flowers102():
    from scipy.io import loadmat
    ids = loadmat(fetch(f"{VGG}/flowers/102/setid.mat"), squeeze_me=True)["tstid"]
    return loadmat(fetch(f"{VGG}/flowers/102/imagelabels.mat"), squeeze_me=True)["labels"][ids - 1].astype(int) - 1


def oxfordiiitpet():
    with tarfile.open(fileobj=fetch(f"{VGG}/pets/data/annotations.tar.gz")) as t:
        lines = t.extractfile("annotations/test.txt").read().decode().split("\n")
    return np.array([int(line.split()[1]) - 1 for line in lines if line.strip()])


def stl10():
    with opened(STL10) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            if m.name.endswith("test_y.bin"):
                return np.frombuffer(t.extractfile(m).read(), dtype=np.uint8).astype(int) - 1
    raise RuntimeError("test_y.bin not found")


def caltech101():
    from sklearn.model_selection import train_test_split
    with zipfile.ZipFile(fetch(CALTECH)) as z, tempfile.TemporaryDirectory() as tmp:
        name = next(n for n in z.namelist() if n.endswith("101_ObjectCategories.tar.gz") and "__MACOSX" not in n)
        with tarfile.open(z.extract(name, tmp)) as t:
            files = [m.name.split("/") for m in t if m.isfile()]
    files = [f[-2:] for f in files if f[-1].endswith(".jpg") and not f[-1].startswith("._")]
    classes = sorted({c for c, _ in files} - {"BACKGROUND_Google"})                 # torchvision's class order
    y = np.repeat(np.arange(len(classes)), [sum(c == k for c, _ in files) for k in classes])
    assert (len(classes), len(y)) == (101, 8677), (len(classes), len(y))
    _, test = train_test_split(np.arange(len(y)), random_state=2024, test_size=0.15, train_size=0.85, stratify=y)
    return y[test]                                                                   # split of data/.../caltech.py


def medmnist(name):
    import medmnist as mm                          # its own downloader: Zenodo answers 403 to this script's requests
    with tempfile.TemporaryDirectory() as tmp:     # 28 px files: same test images and labels as the 224 px ones
        return getattr(mm, MEDMNIST[name])(split="test", download=True, root=tmp, size=28).labels[:, 0].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(EXPECTED_N), choices=list(EXPECTED_N))
    ap.add_argument("--out", default="test_labels.npz")
    args = ap.parse_args()
    labels = dict(np.load(args.out)) if os.path.exists(args.out) else {}
    for ds in args.datasets:
        try:
            y = medmnist(ds) if ds.endswith("mnist") else globals()[ds]()
            assert len(y) == EXPECTED_N[ds], f"{len(y)} labels, expected {EXPECTED_N[ds]}"
            labels[ds] = y.astype(np.int16)
            print(f"ok      {ds}: {len(y)} images, {len(np.unique(y))} classes", flush=True)
        except Exception as e:
            print(f"FAILED  {ds}: {type(e).__name__}: {e}", flush=True)
        np.savez_compressed(args.out, **labels)
    print("saved", os.path.abspath(args.out), "with", sorted(labels), "| missing:", sorted(set(EXPECTED_N) - set(labels)))


if __name__ == "__main__":
    main()
