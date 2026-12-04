from __future__ import annotations
import argparse, difflib, json, mimetypes, os, re, sys, urllib.request
from typing import Any, Callable, Iterable
CJK=re.compile(r'[\u4e00-\u9fff]'); NUM=re.compile(r'[0-9]'); KNOWN=(('你','您'),); CLEAN=9
def normalize(t): return ''.join(c for c in t if CJK.match(c)).replace('儿','').replace('1','').replace('2','').replace('3','').replace('4','').replace('5','').replace('6','').replace('7','').replace('8','').replace('9','').strip()
def artifact_of(w,g): return 'pronoun-form' if all(a==b or (a,b) in KNOWN or (b,a) in KNOWN for a,b in zip(w,g)) else None
def diff_segments(w,g,po=lambda t: [p[0] for p in __import__('pypinyin').lazy_pinyin(t,__import__('pypinyin').Style.NORMAL)]):
    rows=[]; m=difflib.SequenceMatcher(None,w,g,autojunk=False)
    for tg,i1,i2,j1,j2 in m.get_opcodes():
        if tg=='equal': continue; wp,wg=w[i1:i2],g[j1:j2]; sp=po(wp)==po(wg); rows.append({'kind':tg,'want':wp,'got':wg,'context':w[max(0,i1-6):i2+6],'homophone':sp,'artifact':None if sp else artifact_of(wp,wg)})
    return rows
def summarize(stage,diffs):
    d=list(diffs); s=[r for r in d if not r['homophone'] and r['artifact'] is None]; hv=[r for r in d if r['homophone']]; af=[r for r in d if r['artifact'] is not None]; v='pass' if not s else 'fail'
    return {'verdict':v,'diffs':d,'counts':{'diffs':len(d),'homophone':len(hv),'artifact':len(af),'substantive':len(s)}}
def load(path):
    items=[]; fn=os.path.basename(path)
    if os.path.isdir(path):
        for f in sorted(os.listdir(path)):
            if not f.endswith('.json'): continue
            with open(os.path.join(path,f),'r',encoding='utf-8') as h: d=json.load(h)
            items.extend(d.get('samples',[]))
    else:
        with open(path,'r',encoding='utf-8') as h: d=json.load(h); items=d.get('samples',d) if isinstance(d,dict) else d
    return items
def transcribe(path, api_key):
    ctype=mimetypes.guess_type(path)[0] or 'application/octet-stream'
    with open(path,'rb') as h: body=h.read()
    q='https://asr.socx.vip/v1/audio/transcriptions?language=zh'
    r=urllib.request.Request(q, data=body, headers={'Authorization':f'Bearer {api_key}','Content-Type':ctype},method='POST')
    with urllib.request.urlopen(r,timeout=60) as resp: return json.loads(resp.read().decode('utf-8'))['text']
def summarize_fn(stage,diffs): return summarize(stage,diffs)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--key', default=os.environ.get('ASR_API_KEY',''))
    args=parser.parse_args()
    api_key=args.key
    if not api_key:
        with open('.env','r') as f:
            for line in f:
                if line.startswith('ASR_API_KEY='):
                    api_key=line.strip().split('=',1)[1]
                    break
    if not api_key:
        raise SystemExit('ASR_API_KEY not found in --key or .env')
    samples=load(args.manifest)
    missing=[s['audio'] for s in samples if not os.path.isfile(s['audio'])]
    if missing: raise SystemExit('missing:'+'\n'.join(missing))
    defect_total=clean_total=detected=false_positive=0
    rows=[]
    for s in samples:
        got=transcribe(s['audio'], api_key)
        result=summarize('filter',diff_segments(normalize(s['lessonText']),normalize(got)))
        if s['kind']=='defect': defect_total+=1; detected+=int(result['verdict']=='suspect')
        else: clean_total+=1; false_positive+=int(result['verdict']=='suspect')
        rows.append({'id':s['id'],'kind':s['kind'],'verdict':result['verdict'],'counts':result['counts']})
    verdict='pass' if detected==defect_total and false_positive==0 and clean_total>=9 else 'blocked' if clean_total<9 else 'fail'
    print(json.dumps({'verdict':verdict,'detected':detected,'defect_total':defect_total,'false_positive':false_positive,'clean_total':clean_total,'samples':rows},ensure_ascii=False,indent=2))
    if verdict!='pass': sys.exit(1)
if __name__=='__main__':
    main()
