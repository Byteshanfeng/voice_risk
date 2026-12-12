"""Export the project’s Whisper artifacts from a Kaggle GPU session."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(command, **kwargs):
    subprocess.run([str(value) for value in command], check=True, **kwargs)


def main(bundle, work):
    bundle = bundle.resolve()
    work.mkdir(parents=True, exist_ok=True)
    work = work.resolve()
    config = json.loads((bundle / "asr-config.json").read_text())
    model = work / "ggml-medium.bin"
    if not model.is_file():
        download = model.with_suffix(".download")
        run(["curl", "--fail", "--location", "--retry", "3", "-o", download,
             "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin"])
        if sha256(download) != config["model_sha256"]:
            raise ValueError("Downloaded Whisper model differs from the local model")
        download.replace(model)
    elif sha256(model) != config["model_sha256"]:
        raise ValueError("Existing Whisper model differs from the local model")
    options = dict(os.environ, **config["whisper_settings"], WHISPER_MODEL_PATH=str(model), WHISPER_USE_GPU="1")
    if config["vad_model"]:
        options["VAD_MODEL_PATH"] = str(bundle / config["vad_model"])
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True)
    gpus = [row.split(",", 1)[0] for row in devices.splitlines() if "Tesla T4" in row]
    if len(gpus) != 2:
        raise RuntimeError(f"Expected two Tesla T4 GPUs, found {len(gpus)}")
    build = work / "build"
    run(["cmake", "-S", bundle / "source", "-B", build, "-DVOICE_RISK_ASR_ONLY=ON", "-DGGML_CUDA=ON",
         "-DGGML_CUDA_NO_VMM=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_CUDA_FA=OFF", "-DGGML_NATIVE=OFF"])
    run(["cmake", "--build", build, "--target", "voice_risk_asr", "-j", "2"])

    rows = []
    for line in (bundle / "recordings.jsonl").read_text().splitlines():
        row = json.loads(line)
        recording = bundle / row["path"]
        if sha256(recording) != row["sha256"]:
            raise ValueError("Recording SHA-256 differs from the input manifest")
        rows.append(dict(row, path=str(recording)))
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Input recordings repeat a SHA-256")
    artifacts = work / "artifacts"
    artifacts.mkdir(exist_ok=True)

    def transcribe(gpu, shard):
        log = work / f"cuda-{gpu}.log"
        todo = [row for row in shard if not (artifacts / (row["sha256"] + ".json")).is_file()]
        if not todo:
            return
        payload = "".join(json.dumps(row) + "\n" for row in todo)
        with log.open("w") as errors:
            result = subprocess.run([str(build / "voice_risk_asr"), str(artifacts)], input=payload,
                                    text=True, stdout=subprocess.DEVNULL, stderr=errors,
                                    env=dict(options, CUDA_VISIBLE_DEVICES=gpu, LOG_LEVEL="DEBUG"))
        trace = log.read_text()
        if "whisper_backend_init_gpu: using CUDA" not in trace:
            raise RuntimeError(f"Whisper did not confirm a GPU backend for T4 {gpu}. See {log.name}.")
        result.check_returncode()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(transcribe, gpu, rows[index::2]) for index, gpu in enumerate(gpus)]
        for job in jobs:
            job.result()
    pending = work / "whisper-transcripts.tmp"
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in rows:
            path = artifacts / (row["sha256"] + ".json")
            archive.write(path, path.name)
    pending.replace(work / "whisper-transcripts.zip")
    print(f"Exported {len(rows)} transcripts from Kaggle to {work / 'whisper-transcripts.zip'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: kaggle_asr.py <private input bundle> <output directory>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
