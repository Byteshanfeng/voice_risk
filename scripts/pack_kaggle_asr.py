"""Pack only the ASR source and a local recording manifest for a private Kaggle input."""
import json
from pathlib import Path
import sys
import zipfile

from kaggle_asr import sha256
from mvp_annotation_tool import config


def pack(manifest, target):
    root = Path(__file__).resolve().parents[1]
    env = config()
    model = root / env.get("WHISPER_MODEL_PATH", "third_party/whisper.cpp/ggml-medium.bin")
    settings = {key: env[key] for key in (
        "WHISPER_LANGUAGE", "WHISPER_SAMPLING", "WHISPER_BEAM_SIZE", "WHISPER_BEST_OF",
        "WHISPER_THREADS", "WHISPER_INITIAL_PROMPT", "WHISPER_WORD_TIMESTAMPS",
        "WHISPER_ENTROPY_THOLD", "WHISPER_LOGPROB_THOLD", "VAD_ENABLED", "VAD_THRESHOLD",
    ) if key in env}
    vad = env.get("VAD_MODEL_PATH")
    vad_name = "models/" + Path(vad).name if vad else ""
    rows = []
    seen = set()
    prefix = (root / "samples").resolve()
    sources = [
        "CMakeLists.txt", "src/asr_main.cpp", "src/recording_asr.cpp", "src/whisper_runner.cpp",
        "src/logger.cpp", "src/recording_pcm.h",
        "src/packet_recording.cpp", "include/recording_asr.h", "include/whisper_runner.h",
        "include/packet_recording.h", "include/types.h", "include/env_utils.h", "include/logger.h",
        "third_party/nlohmann/json.hpp",
    ]
    whisper = root / "third_party/whisper.cpp"
    sources.extend(str((whisper / name).relative_to(root)) for name in ("CMakeLists.txt", "LICENSE"))
    for folder in ("cmake", "ggml", "src", "include"):
        sources.extend(str(path.relative_to(root)) for path in (whisper / folder).rglob("*") if path.is_file())

    pending = target.with_suffix(".partial")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sources:
            archive.write(root / name, "source/" + name)
        archive.write(root / "scripts/kaggle_asr.py", "kaggle_asr.py")
        if vad:
            archive.write(root / vad, vad_name)
        archive.writestr("asr-config.json", json.dumps({
            "whisper_settings": settings, "model_sha256": sha256(model), "vad_model": vad_name,
        }))
        for row in json.loads(manifest.read_text()):
            path = (prefix / row["path"]).resolve(strict=True)
            if not path.is_relative_to(prefix) or path.suffix.lower() not in {".rec", ".wav", ".mp3", ".m4a", ".flac"}:
                raise ValueError("Invalid source recording path")
            fingerprint = sha256(path)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            name = f"recordings/{fingerprint}{path.suffix.lower()}"
            archive.write(path, name)
            rows.append({"path": name, "sha256": fingerprint})
        if not rows:
            raise ValueError("No recordings in the selected manifest")
        archive.writestr("recordings.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    pending.replace(target)
    print(f"Packaged {len(rows)} unique audio files in {target}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: pack_kaggle_asr.py <local manifest.json> <private dataset.zip>")
    pack(Path(sys.argv[1]), Path(sys.argv[2]))
