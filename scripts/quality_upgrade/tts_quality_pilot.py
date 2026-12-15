"""Paired Piper synthesis pilot: only speech normalization differs."""
import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
from pathlib import Path

from voicerag.tts.engine import PiperEngine
from voicerag.tts.service import TTSService
from voicerag.tts.normalize import split_text, normalize_text
from voicerag.tts.quality_pronunciation import prepare_speech

CASES = [
    ("T01","Zero Padding trong Convolution là việc thêm các giá trị 0 vào biên của đầu vào."),
    ("T02","Kích thước output là 7x7 khi sử dụng input 7x7, kernel 3x3, stride 1 và padding 1."),
    ("T03","Dropout giúp giảm overfitting trong quá trình huấn luyện."),
    ("T04","Autoencoder học biểu diễn đặc trưng bằng kiểu học không giám sát."),
    ("T05","CNN và RNN là hai loại mạng nơ ron khác nhau."),
    ("T06","Forget gate trong LSTM quyết định phần thông tin được giữ lại."),
    ("T07","Adam khác SGD ở cách cập nhật tham số."),
    ("T08","ReLU giúp giảm vanishing gradient."),
    ("T09","Word2Vec học biểu diễn từ dựa trên ngữ cảnh."),
    ("T10","VAE và GAN là hai họ mô hình sinh."),
    ("T11","Kênh truyền hình CNN phát sóng tin tức."),
    ("T12","Mã thứ nhất là LIME-42. Mã thứ hai là LOTUS-83."),
    ("T13","Hôm nay bạn muốn học gì?"),
    ("T14","Tốc độ chính xác là 95%."),
    ("T15","Deep Learning học đặc trưng từ dữ liệu."),
    ("T16","GPU và CPU có nhiệm vụ khác nhau."),
]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--model-dir",type=Path,default=Path("models/tts"))
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("Output directory must be empty; use a new path.")
    engine=PiperEngine(args.model_dir)
    service=TTSService(engine,out/"tmp")
    if not engine.health()["model_available"]:
        raise SystemExit("Missing existing Piper model.")
    manifest={"protocol":"p4_3_paired_v1","seed":2025,"repeats":2,
              "model_sha256":sha(engine.model_path),"config_sha256":sha(engine.config_path),
              "engine":engine.health(),"cases":CASES,"note":"Synthesis only; no MOS or pronunciation accuracy claim."}
    (out/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    previous=os.environ.get("VOICERAG_TTS_QUALITY")
    rows=[]
    try:
        os.environ["VOICERAG_TTS_QUALITY"]="0"
        warm=service.synthesize("Xin chào.")
        Path(warm.audio_path).unlink()
        jobs=[(id,text,arm,repeat) for id,text in CASES for arm in ("baseline","quality") for repeat in (1,2)]
        random.Random(2025).shuffle(jobs)
        for id,text,arm,repeat in jobs:
            os.environ["VOICERAG_TTS_QUALITY"]="1" if arm=="quality" else "0"
            result=service.synthesize(text)
            target=out/"audio"/f"{id}_{arm}_{repeat}.wav"
            target.parent.mkdir(exist_ok=True)
            Path(result.audio_path).replace(target)
            spoken=" ".join(prepare_speech(c) if arm=="quality" else c for c in split_text(result.normalized_text))
            row={"id":id,"arm":arm,"repeat":repeat,"input":text,
                 "baseline_normalized":result.normalized_text,"speech_text":spoken,
                 "audio":str(target.relative_to(out)),"sha256":sha(target),
                 "sample_rate_hz":result.sample_rate_hz,"duration_ms":result.audio_duration_ms,
                 "processing_ms":result.processing_ms,"synthesis_ms":result.synthesis_ms,"rtf":result.rtf}
            rows.append(row)
            with (out/"predictions.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(id,arm,repeat,round(result.processing_ms,1),flush=True)
    finally:
        if previous is None: os.environ.pop("VOICERAG_TTS_QUALITY",None)
        else: os.environ["VOICERAG_TTS_QUALITY"]=previous
    summary=[]
    for arm in ("baseline","quality"):
        sub=[r for r in rows if r["arm"]==arm]
        summary.append({"arm":arm,"n":len(sub),"changed_text":sum(r["speech_text"]!=r["baseline_normalized"] for r in sub),
                        "p50_processing_ms":statistics.median(r["processing_ms"] for r in sub),
                        "p50_rtf":statistics.median(r["rtf"] for r in sub),
                        "p50_duration_ms":statistics.median(r["duration_ms"] for r in sub)})
    with (out/"summary.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
