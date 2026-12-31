"""Claude zero-shot AIS coding in direct or hierarchy-guided mode.

Shares codebook loading and output validation with the GPT API scripts.
For the reported medium-effort configuration, explicitly pass --effort medium;
the original CLI default is retained. Use --action dry-run before paid calls.
The fcntl run lock requires a Unix-like execution environment.
"""
import argparse, copy, hashlib, json, os, time, uuid, fcntl
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
import gpt61_test_resume_explicit_cache as base
import gpt61_hierarchical_d1_to_d6_dual_output as hier


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, path)


def append(path, row):
    with path.open('a', encoding='utf8') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode', choices=['full','hier'], required=True)
    p.add_argument('--action', choices=['dry-run','pilot','submit','collect','eval'], required=True)
    p.add_argument('--model', default='claude-opus-5-5')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--codebook-csv', required=True)
    p.add_argument('--output-dir', default='results/claude')
    p.add_argument('--only-split', choices=['internal_val','internal_test','external_val'], default='internal_val')
    p.add_argument('--truncate-modernbert', action='store_true'); p.add_argument('--max5-merge', action='store_true')
    p.add_argument('--max-tokens', type=int, default=4096); p.add_argument('--max-output-tokens', type=int, default=8192)
    p.add_argument('--effort', default='low'); p.add_argument('--max-new-cases', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=100); p.add_argument('--max-batch-mb', type=int, default=24)
    p.add_argument('--retry-failed', action='store_true'); p.add_argument('--no-cache', action='store_true')
    p.add_argument('--cache-ttl', choices=['5m','1h'], default='5m'); p.add_argument('--wait', action='store_true')
    p.add_argument('--enum-schema', action='store_true', help='Try original large enums; provider may reject schema complexity')
    a=p.parse_args()
    if min(a.max_new_cases,a.batch_size,a.max_batch_mb,a.max_tokens,a.max_output_tokens)<=0: p.error('Limits must be positive')
    if a.max5_merge and not a.truncate_modernbert: p.error('merge requires truncation')
    cb=pd.read_csv(a.codebook_csv,dtype=str,encoding='utf-8-sig').fillna(''); cb['code']=cb.code.str.strip()
    if not cb.code.str.fullmatch(r'\d{6}').all() or cb.code.duplicated().any() or (cb.description.str.strip()=='').any(): raise ValueError('Invalid codebook')
    codes=set(cb.code); four={c[:4] for c in codes}; book='\n'.join(f'{c} | {d}' for c,d in zip(cb.code,cb.description))
    system=hier.SYSTEM if a.mode=='hier' else base.SYSTEM
    schema=copy.deepcopy(hier.create_schema(codes)['schema'] if a.mode=='hier' else base.SCHEMA['schema'])
    if a.mode=='full' and a.enum_schema:
        schema['properties']['ranked_codes']['items']['enum']=sorted(codes); schema['properties']['ranked_d1234']['items']['enum']=sorted(four)
    if not a.enum_schema:
        for prop in schema['properties'].values(): prop['items'].pop('enum',None)
    tok=None
    if a.truncate_modernbert:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(base.MODEL_BACKBONE,use_fast=True)
    prefix={'internal_val':'val','internal_test':'test','external_val':'ext_val'}[a.only_split]
    csv=Path(a.data_dir)/f'filteredv3_{prefix}_exam_merged_hospital_split_v2.csv'
    cases=base.load_cases(csv,codes,tok,a.max_tokens,a.max5_merge); byid={c[0]:c for c in cases}
    shared='ALLOWED SIX-DIGIT AIS CODES (code | description):\n'+book
    def params(reports):
        block={'type':'text','text':shared}
        if not a.no_cache: block['cache_control']={'type':'ephemeral','ttl':a.cache_ttl}
        tail='\n\nRADIOLOGY REPORTS FOR ONE CASE:\n'+'\n\n'.join(f'[EXAM {i} | {e}]\n{t}' for i,(e,t) in enumerate(reports,1))
        if a.mode=='full': tail+='\n\nReturn exactly 30 ranked, distinct six-digit candidate codes.'
        return dict(model=a.model,max_tokens=a.max_output_tokens,system=system,messages=[{'role':'user','content':[block,{'type':'text','text':tail}]}],thinking={'type':'adaptive'},output_config={'effort':a.effort,'format':{'type':'json_schema','schema':schema}})
    if a.action=='dry-run':
        print('cases',len(cases),'codebook',len(codes),'first_request_bytes',len(json.dumps(params(cases[0][1]),ensure_ascii=False).encode())); return
    out=Path(a.output_dir)/a.mode/'hospital_split_v2'/a.only_split; out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(model=a.model,mode=a.mode,split=a.only_split,csv=str(csv),codebook_sha256=digest(book),system_sha256=digest(system),schema_sha256=digest(json.dumps(schema,sort_keys=True)),data_sha256=digest(json.dumps(cases,ensure_ascii=False)),truncate=a.truncate_modernbert,merge=a.max5_merge,max_tokens=a.max_tokens,max_output_tokens=a.max_output_tokens,effort=a.effort,cache=not a.no_cache,ttl=a.cache_ttl)
    meta=out/'run_config.json'
    if meta.exists() and json.loads(meta.read_text())!=config: raise ValueError('Configuration mismatch; use new output directory')
    if not meta.exists(): atomic(meta,config)
    path=out/'predictions.jsonl'; saved=base.read_jsonl(path)
    manifests=out/'batches'; manifests.mkdir(exist_ok=True)
    client=None
    if a.action!='eval':
        from anthropic import Anthropic
        load_dotenv(); client=Anthropic(max_retries=0,timeout=180)
    def record(cid,msg=None,error=None,batch_id=None,request_id=None):
        _,reports,gt=byid[cid]; row=dict(case_id=cid,gt_codes=gt,n_exams=len(reports),status='error',ranked_codes=[],ranked_d1234=[],assigned_codes=[],batch_id=batch_id,request_id=request_id)
        if msg is not None:
            u=msg.usage; normal=u.input_tokens; read=getattr(u,'cache_read_input_tokens',0) or 0; write=getattr(u,'cache_creation_input_tokens',0) or 0
            row.update(input_tokens=normal+read+write,uncached_input_tokens=normal,cached_tokens=read,cache_write_tokens=write,output_tokens=u.output_tokens,response_id=msg.id,usage=u.model_dump(mode='json'),stop_reason=msg.stop_reason)
            try:
                if msg.stop_reason!='end_turn': raise ValueError(f'stop_reason={msg.stop_reason}')
                data=json.loads(''.join(b.text for b in msg.content if b.type=='text'))
                if set(data)!=set(schema['required']): raise ValueError('Unexpected schema keys')
                for k,allowed in [('ranked_codes',codes),('ranked_d1234',four)]:
                    v=data[k]
                    if not isinstance(v,list) or len(v)!=30 or len(set(v))!=30 or not set(v)<=allowed: raise ValueError(f'Invalid {k}')
                if a.mode=='hier':
                    data,added=hier.close_hierarchy(data,codes); hier.check_response(data,codes); row['hierarchy_closure_added']=added
                row.update(data); row['status']='ok'
            except Exception as e: error=str(e)
        if error: row['error']=error
        append(path,row); saved[cid]=row
        print('[RESULT]',request_id,row['status'], 'input',row.get('input_tokens'), 'cache_read',row.get('cached_tokens'),flush=True)
    pending=set()
    for f in manifests.glob('*.json'):
        m=json.loads(f.read_text());
        if m['state']!='collected': pending.update(m['mapping'].values())
    eligible=[c for c in cases if c[0] not in pending and (c[0] not in saved or (a.retry_failed and saved[c[0]]['status']=='error'))][:a.max_new_cases]
    if a.action=='pilot':
        for cid,reports,_ in eligible:
            try: msg=client.messages.create(**params(reports))
            except Exception as e: print('[API ERROR]',type(e).__name__,str(e)[:500]); break
            record(cid,msg,request_id=uuid.uuid4().hex)
    if a.action=='submit':
        requests=[]; mapping={}; size=0
        def submit():
            if not requests: return
            f=manifests/(uuid.uuid4().hex+'.json'); m=dict(state='submitting',mapping=dict(mapping)); atomic(f,m)
            batch=client.messages.batches.create(requests=requests); m.update(state='submitted',batch_id=batch.id); atomic(f,m); print('[SUBMITTED]',batch.id,len(requests),flush=True)
        for cid,reports,_ in eligible:
            rid=uuid.uuid4().hex; req={'custom_id':rid,'params':params(reports)}; n=len(json.dumps(req,ensure_ascii=True).encode())+2
            if n>a.max_batch_mb*1000000: raise ValueError('Single request exceeds local batch byte cap')
            if requests and (len(requests)>=a.batch_size or size+n>a.max_batch_mb*1000000):
                submit(); requests=[]; mapping={}; size=0
            requests.append(req); mapping[rid]=cid; size+=n
        submit()
    if a.action=='collect':
        for f in sorted(manifests.glob('*.json')):
            m=json.loads(f.read_text())
            if m['state']=='collected': continue
            if not m.get('batch_id'): print('[MANUAL RECOVERY REQUIRED]',f); continue
            bid=m['batch_id']; b=client.messages.batches.retrieve(bid)
            while a.wait and b.processing_status!='ended': time.sleep(30); b=client.messages.batches.retrieve(bid)
            print('[BATCH]',bid,b.processing_status,b.request_counts)
            if b.processing_status!='ended': continue
            done={r.get('request_id') for r in saved.values() if r.get('batch_id')==bid}
            for r in client.messages.batches.results(bid):
                rid=r.custom_id
                if rid in done: continue
                result=r.result; cid=m['mapping'][rid]
                if result.type=='succeeded': record(cid,result.message,batch_id=bid,request_id=rid)
                else: record(cid,error=str(result),batch_id=bid,request_id=rid)
                done.add(rid)
            if done!=set(m['mapping']): raise RuntimeError('Missing batch results; not marked collected')
            m['state']='collected'; atomic(f,m)
    if a.action in ('pilot','collect','eval'):
        train=base.load_cases(Path(a.data_dir)/'filteredv3_train_exam_merged_hospital_split_v2.csv',codes,None,a.max_tokens); seen={c for _,_,gt in train for c in gt}
        rows=[saved[cid] for cid,_,_ in cases if cid in saved]; valid=[r for r in rows if r['status']=='ok']
        s=hier.compute_summary(rows,a.only_split,csv,a.model,seen) if a.mode=='hier' else base.summarize(rows,a.only_split,csv,'hospital_split_v2',a.model)
        for k in base.TOPKS:
            for name,subset in [('seen',seen),('unseen',codes-seen)]:
                den=sum(len(set(r['gt_codes'])&subset) for r in valid); num=sum(len(set(r['ranked_codes'][:k])&set(r['gt_codes'])&subset) for r in valid); s[f'{name}_recall_at_{k}']=num/den if den else None
        s.update(n_expected_cases=len(cases),n_missing_cases=len(cases)-len(rows),complete=len(valid)==len(cases))
        atomic(out/'metrics.json',s); pd.DataFrame(rows).to_csv(out/'case_predictions.csv',index=False,encoding='utf-8-sig'); print('[METRICS]',json.dumps(s))

if __name__=='__main__': main()
