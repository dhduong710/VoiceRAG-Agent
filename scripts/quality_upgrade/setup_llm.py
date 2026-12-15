"""Download the candidate GGUF at a resolved revision; verify Hub LFS SHA256."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
ROOT=Path(__file__).resolve().parents[2]
REPO='lmstudio-community/Qwen3-4B-Instruct-2507-GGUF'
DEST=ROOT/'models/llm/quality_upgrade'
FILE=DEST/'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
RECEIPT=DEST/'receipt.json'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def verify():
    r=json.loads(RECEIPT.read_text())
    if r['repo']!=REPO or not r['revision'] or sha(FILE)!=r['sha256']:
        raise ValueError('GGUF identity/checksum mismatch')
    return r

def main():
    if RECEIPT.exists(): print(json.dumps(verify(),indent=2));return
    if FILE.exists(): raise ValueError('Unreceipted candidate file; move it aside first')
    api=HfApi();info=api.model_info(REPO,files_metadata=True)
    matches=[s for s in info.siblings if s.rfilename.lower().endswith('q4_k_m.gguf')]
    if len(matches)!=1 or not info.sha: raise ValueError('Expected one Q4_K_M GGUF at a pinned revision')
    item=matches[0]; expected=item.lfs.sha256 if item.lfs else None
    if not expected: raise ValueError('No LFS SHA256 in model metadata')
    cached=Path(hf_hub_download(REPO,item.rfilename,revision=info.sha))
    if sha(cached)!=expected: raise ValueError('Downloaded GGUF checksum mismatch')
    import shutil
    DEST.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(cached,FILE)
    r={'repo':REPO,'revision':info.sha,'filename':item.rfilename,'sha256':expected}
    RECEIPT.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(verify(),indent=2))
if __name__=='__main__': main()
