"""Install pinned browser libraries and models outside the checkout."""

import hashlib
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

CACHE = Path.home() / ".cache/so101-assistant"
FILES = {
    "/vision.mjs": CACHE / "package/vision_bundle.mjs",
    "/hand.task": CACHE / "hand.task",
    "/vosk.js": CACHE / "speech/package/dist/vosk.js",
    "/english.tar.gz": CACHE / "english.tar.gz",
    "/pointing.mjs": Path(__file__).with_name("pointing.mjs"),
}
for variant in ("internal", "nosimd_internal"):
    for ext in ("wasm", "js"):
        name = f"vision_wasm_{variant}.{ext}"
        FILES["/wasm/" + name] = CACHE / "package/wasm" / name


def install():
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:

        def fetch(url, digest):
            path = Path(tmp) / url.split("/")[-1]
            urllib.request.urlretrieve(url, path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected download checksum: {url}")
            return path

        for url, digest, folder in (
            (
                "@mediapipe/tasks-vision/-/tasks-vision-0.10.22-rc.20250304.tgz",
                "22394f64b4ad92d1e97a586ea08002d73735a390b726af40beac9bb3b0cc6563",
                CACHE,
            ),
            (
                "vosk-browser/-/vosk-browser-0.0.8.tgz",
                "fd16fc7e64c935d7a79cf07c8f67d84232b6485376a59144af8a234979a9a4b4",
                CACHE / "speech",
            ),
        ):
            with tarfile.open(fetch("https://registry.npmjs.org/" + url, digest)) as bundle:
                bundle.extractall(folder, filter="data")
        fetch(
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task",
            "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        ).replace(CACHE / "hand.task")
        speech = fetch(
            "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
            "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
        )
        with zipfile.ZipFile(speech) as archive:
            archive.extractall(tmp)
        with tarfile.open(CACHE / "english.tar.gz", "w:gz") as tar:
            tar.add(speech.with_suffix(""), arcname="model")


if __name__ == "__main__":
    install()
