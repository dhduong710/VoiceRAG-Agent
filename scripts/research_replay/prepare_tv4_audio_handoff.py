"""Join reviewed recording scripts to TV1 audio manifests for TV2; never publish gold."""
import argparse, csv, pathlib, sys

def read(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def keyed(rows):
    out={}
    for r in rows:
        a=r.get('audio_id')
        if not a or a in out:raise ValueError('Missing/duplicate audio_id: '+str(a))
        out[a]=r
    return out

def run(plans,root,mode,out):
    expected=keyed([r for p in plans for r in read(p)])
    if not expected:raise ValueError('Empty recording plan')
    if len({r['split'] for r in expected.values()})!=1:raise ValueError('Process validation and test separately')
    def check_file(p):
        file=(root/p).resolve()
        if not file.is_relative_to(root.resolve()) or not file.is_file():raise ValueError('Missing/unsafe WAV: '+p)
    if mode=='source':
        result=list(expected.values())
        for r in result:check_file(r['relative_path'])
    else:
        rows=keyed(read(root/'audio_manifest.csv'));result=[]; seen=set()
        for a,r in rows.items():
            parent=r.get('source_audio_id') or a
            if parent not in expected:raise ValueError('Audio not in reviewed recording plan: '+a)
            ref=expected[parent]
            for k in ('question_id','speaker_code','split'):
                if r.get(k)!=ref[k]:raise ValueError(f'{a}: {k} mismatch')
            condition=r.get('condition'); pair=(parent,condition)
            if condition not in ('clean-original','noisy-light','noisy-hard') or pair in seen:raise ValueError('Bad/duplicate condition: '+a)
            if condition=='clean-original' and (a!=parent or r['relative_path']!=ref['relative_path']):raise ValueError('Clean ID/path mismatch: '+a)
            if condition!='clean-original' and (not r.get('source_audio_id') or a==parent):raise ValueError('Invalid noise lineage: '+a)
            check_file(r['relative_path']);seen.add(pair)
            result.append(dict(r,reference_transcript=ref['reference_transcript']))
        if seen!={(a,c) for a in expected for c in ('clean-original','noisy-light','noisy-hard')}:raise ValueError('Incomplete clean/noise coverage')
    if out.exists():raise ValueError('Refusing to overwrite '+str(out))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    print(f'PASS: {len(result)} {mode} rows; output={out}; not official/frozen')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=pathlib.Path,nargs='+',required=True);p.add_argument('--root',type=pathlib.Path,required=True);p.add_argument('--mode',choices=['source','asr'],required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
    try:run(a.plan,a.root,a.mode,a.out)
    except (OSError,ValueError,KeyError) as e:p.exit(1,f'BLOCKED: {e}\n')
if __name__=='__main__':main()
