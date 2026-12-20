"""Research-only YAMNet smoke test on a small, checksummed ESC-50 subset."""
import argparse,csv,hashlib,json,subprocess,time
from pathlib import Path
from . import acquire_airtlab as a

REPO='karolpiczak/ESC-50'
REVISION='33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
MODEL_SHA='4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf'
LABEL_SHA='8e1267a120c1932b7273c0d0e0c5529edbb9a35512b437b1c8982baa59047051'
EXPECTED={'dog':{'Dog','Bark','Canidae, dogs, wolves'},'rain':{'Rain','Raindrop','Rain on surface'},'clapping':{'Clapping'},'siren':{'Siren','Police car (siren)','Ambulance (siren)','Fire engine, fire truck (siren)','Civil defense siren'},'door_wood_knock':{'Knock'}}

def acquire(data,uuid):
    dest=data/'raw/esc50-smoke'
    manifest=dest/'manifest.json'
    if manifest.exists():
        existing=json.loads(manifest.read_text())
        if existing['revision']!=REVISION: raise ValueError('Unexpected existing dataset revision')
        return existing
    revision=REVISION
    with a.request(f'https://api.github.com/repos/{REPO}/git/trees/{revision}?recursive=1') as r:
        tree=json.load(r)
    if tree.get('truncated'): raise RuntimeError('Incomplete upstream inventory')
    blobs={x['path']:x for x in tree['tree'] if x['type']=='blob'}
    def get(name):
        item=blobs[name]
        file=dest/name
        a.download_file(data,file,f'https://raw.githubusercontent.com/{REPO}/{revision}/{name}',item['size'],lambda p:a.verify(p,item))
        return file,item
    a.storage(data,uuid,16*1024**2)
    meta,_=get('meta/esc50.csv')
    get('LICENSE')
    rows=list(csv.DictReader(meta.open(newline='')))
    selected=[]
    for category in EXPECTED:
        sources=set()
        for fold in ('1','2'):
            pool=sorted((r for r in rows if r['category']==category and r['fold']==fold and r['src_file'] not in sources),key=lambda r:r['filename'])
            row=pool[0];sources.add(row['src_file'])
            _,item=get('audio/'+row['filename'])
            selected.append({'category':category,'fold':fold,'source_file':row['src_file'],'filename':row['filename'],'git_blob':item['sha'],'size':item['size'],'esc10':row['esc10']})
    result={'repository':REPO,'revision':revision,'license':'ESC-50 dataset CC BY-NC 3.0; ESC-10 CC BY 3.0; consult included LICENSE for individual source credits','media':selected,'purpose':'research smoke test only; do not redistribute recordings'}
    manifest.write_text(json.dumps(result,indent=2)+'\n')
    return result

def benchmark(data,manifest,output):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter
    weights=data/'weights'
    model=weights/'yamnet.tflite'; labels_path=weights/'yamnet_label_list.txt'
    for f,h in ((model,MODEL_SHA),(labels_path,LABEL_SHA)):
        if hashlib.sha256(f.read_bytes()).hexdigest()!=h: raise ValueError('Model checksum mismatch')
    labels=labels_path.read_text().splitlines()
    if len(labels)!=521: raise ValueError('Unexpected label count')
    interpreter=Interpreter(model_path=str(model),num_threads=1);interpreter.allocate_tensors()
    inp=interpreter.get_input_details()[0];out=interpreter.get_output_details()[0]
    if np.prod(inp['shape'])!=15600 or np.prod(out['shape'])!=521: raise ValueError('Unexpected tensor shape')
    timings=[];results=[]
    for row in manifest['media']:
        path=data/'raw/esc50-smoke/audio'/row['filename']
        if not a.verify(path,{'size':row['size'],'sha':row['git_blob']}): raise ValueError('Invalid media')
        audio=subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','f32le','-ac','1','-ar','16000','pipe:1'],check=True,capture_output=True,timeout=20)
        x=np.frombuffer(audio.stdout,dtype='<f4')
        if len(x)<15600 or not np.isfinite(x).all(): raise ValueError('Invalid decoded audio')
        windows=[]
        for offset in range(0,len(x)-15600+1,7800):
            window=np.clip(x[offset:offset+15600],-1,1).reshape(inp['shape']).astype(np.float32)
            t=time.perf_counter();interpreter.set_tensor(inp['index'],window);interpreter.invoke();scores=interpreter.get_tensor(out['index']).ravel().copy()
            timings.append((time.perf_counter()-t)*1000)
            if not np.isfinite(scores).all(): raise ValueError('Nonfinite outputs')
            windows.append(scores)
        averaged=np.mean(windows,axis=0)
        top=[{'label':labels[j],'score':float(averaged[j])} for j in np.argsort(averaged)[-5:][::-1]]
        results.append({'file':row['filename'],'expected_category':row['category'],'top5':top,'top5_match':any(v['label'] in EXPECTED[row['category']] for v in top)})
    report={'status':'research_smoke_only','model_sha256':MODEL_SHA,'source_manifest':manifest,'clips':len(results),'top5_matches':sum(r['top5_match'] for r in results),'median_window_ms':float(np.median(timings)),'results':results,'limitations':'Small curated sample; possible AudioSet pretraining overlap; not independently validated threat accuracy; no alerts or actuation.'}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--filesystem-uuid',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    benchmark(args.data.resolve(),acquire(args.data.resolve(),args.filesystem_uuid),args.output)
