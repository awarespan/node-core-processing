"""Research-only dog behaviour and dog-human interaction classifiers from PRS-Group28 pose sequences."""
import argparse,csv,json,hashlib,time,pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix

DOG_CLASSES=['eating_drinking','lying_sleeping','sitting','standing','walking_run']
INTERACTION_CLASSES=['feeding','no_interaction','petting','playing_together']

def read_rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def skeleton_path(root,task,row):
    cid=row['clip_id']
    if task=='dog_behavior' and row['split']=='train':return root/'data/skeletons_generated_APT'/f'{cid}.npz'
    prefix='dog_' if task=='dog_behavior' else 'interaction_'
    return root/'data/skeletons_generated'/f'{prefix}{cid}.npz'

def _stats(a):
    a=np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)
    return np.concatenate([np.mean(a,axis=0),np.std(a,axis=0),np.quantile(a,.1,axis=0),np.quantile(a,.9,axis=0),np.min(a,axis=0),np.max(a,axis=0)])

def subject_features(skel,box,image_size):
    # Inputs are T x 17 x 3 keypoints and T x 5 xyxy+confidence boxes.
    T=skel.shape[0];w_img=float(image_size[0]);h_img=float(image_size[1])
    b=np.nan_to_num(box);x1,y1,x2,y2,bs=b.T;bw=np.maximum(x2-x1,1.);bh=np.maximum(y2-y1,1.)
    conf=np.clip(np.nan_to_num(skel[:,:,2]),0,1);valid=(conf>.05)&(bs[:,None]>.05)
    x=(skel[:,:,0]-x1[:,None])/bw[:,None];y=(skel[:,:,1]-y1[:,None])/bh[:,None]
    x=np.where(valid,x,0.);y=np.where(valid,y,0.)
    xy=np.stack([x,y,conf],axis=-1)
    # Fixed temporal resolution makes clips comparable despite variable FPS/duration.
    old=np.linspace(0,1,T);new=np.linspace(0,1,48)
    seq=np.stack([np.stack([np.interp(new,old,xy[:,j,k]) for k in range(3)],axis=1) for j in range(17)],axis=1)
    vel=np.diff(seq[:,:,:2],axis=0,prepend=seq[:1,:,:2]);speed=np.linalg.norm(vel,axis=2)
    feat=[_stats(seq.reshape(48,-1)),_stats(vel.reshape(48,-1)),_stats(speed)]
    cx=((x1+x2)/2)/max(w_img,1);cy=((y1+y2)/2)/max(h_img,1)
    bw=bw/max(w_img,1);bh=bh/max(h_img,1);area=bw*bh
    global_seq=np.stack([cx,cy,bw,bh,area,bs],axis=1)
    oldg=np.linspace(0,1,T);g=np.stack([np.interp(new,oldg,global_seq[:,i]) for i in range(global_seq.shape[1])],axis=1)
    gv=np.diff(g[:,:2],axis=0,prepend=g[:1,:2]);feat.extend([_stats(g),_stats(gv),np.array([np.mean(speed),np.std(speed),np.max(speed),np.mean(valid),np.mean(bs>.05)])])
    return np.concatenate(feat).astype(np.float32),np.stack([cx,cy,bw,bh,bs],axis=1)

def extract_features(path,task):
    z=np.load(path,allow_pickle=False);s=z['skeletons'].astype(np.float32);b=z['boxes'].astype(np.float32);size=z['image_size'].astype(np.float32)
    dog,db=subject_features(s[1],b[1],size)
    if task=='dog_behavior':return dog
    person,pb=subject_features(s[0],b[0],size)
    # Relative dog-person geometry and overlap over time.
    dcx,dcy,dw,dh,ds=db.T;pcx,pcy,pw,ph,ps=pb.T
    dx=dcx-pcx;dy=dcy-pcy;dist=np.sqrt(dx*dx+dy*dy)
    ix=np.maximum(0,np.minimum(dcx+dw/2,pcx+pw/2)-np.maximum(dcx-dw/2,pcx-pw/2))
    iy=np.maximum(0,np.minimum(dcy+dh/2,pcy+ph/2)-np.maximum(dcy-dh/2,pcy-ph/2))
    inter=ix*iy;union=dw*dh+pw*ph-inter;iou=inter/np.maximum(union,1e-6)
    rel=np.stack([dx,dy,dist,iou,ds,ps],axis=1)
    old=np.linspace(0,1,len(rel));new=np.linspace(0,1,48);rel=np.stack([np.interp(new,old,rel[:,i]) for i in range(rel.shape[1])],axis=1)
    return np.concatenate([dog,person,_stats(rel),_stats(np.diff(rel[:,:3],axis=0,prepend=rel[:1,:3]))]).astype(np.float32)
def label_of(row,task):
    if task=='dog_behavior':return row['behavior_label']
    return {'hand_feeding':'feeding'}.get(row['interaction'],row['interaction'])
def load_task_rows(root,manifest,task):
    rows=read_rows(manifest);classes=DOG_CLASSES if task=='dog_behavior' else INTERACTION_CLASSES
    rows=[r for r in rows if r.get('valid')=='1' and label_of(r,task) in classes]
    for r in rows:
        p=skeleton_path(root,task,r)
        if not p.is_file():raise FileNotFoundError(f"missing skeleton for {r['clip_id']}: {p}")
        r['_path']=str(p);r['_label']=label_of(r,task)
    return rows,classes
def build_matrix(rows,task,classes):
    X=[];y=[]
    for i,r in enumerate(rows,1):
        X.append(extract_features(Path(r['_path']),task));y.append(classes.index(r['_label']))
        if i%50==0:print('FEATURES',task,i,'/',len(rows),flush=True)
    return np.asarray(X,np.float32),np.asarray(y,np.int64)
def score_report(y,pred,classes):
    pr,rc,f1,sup=precision_recall_fscore_support(y,pred,labels=list(range(len(classes))),zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),
      'per_class':{c:{'precision':float(pr[i]),'recall':float(rc[i]),'f1':float(f1[i]),'support':int(sup[i])} for i,c in enumerate(classes)},
      'confusion_matrix':confusion_matrix(y,pred,labels=list(range(len(classes)))).tolist()}
def candidates(seed):
    return [('ExtraTrees',ExtraTreesClassifier(n_estimators=600,max_features=.5,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=seed)),
            ('RandomForest',RandomForestClassifier(n_estimators=600,max_features='sqrt',min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=2,random_state=seed))]
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['dog_behavior','interaction'],required=True)
    p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.run.exists():raise FileExistsError(a.run)
    np.random.seed(a.seed);a.run.mkdir(parents=True)
    rows,classes=load_task_rows(a.dataset_root,a.manifest,a.task)
    if a.task=='dog_behavior':
        apt=[r for r in rows if r['split']=='train'];dev=[r for r in rows if r['split']=='dev'];test=[r for r in rows if r['split']=='test']
        if (len(apt),len(dev),len(test))!=(31,137,33):raise ValueError(f'unexpected official dog splits: {(len(apt),len(dev),len(test))}')
        Xapt,yapt=build_matrix(apt,a.task,classes);Xdev,ydev=build_matrix(dev,a.task,classes);Xtest,ytest=build_matrix(test,a.task,classes)
        folds=sorted({int(r['cv_fold']) for r in dev});cv={}
        for name,proto in candidates(a.seed):
            oy=[];op=[];scores=[]
            for fold in folds:
                trmask=np.array([int(r['cv_fold'])!=fold for r in dev]);vamask=~trmask
                m=proto.__class__(**proto.get_params());m.fit(np.concatenate([Xapt,Xdev[trmask]]),np.concatenate([yapt,ydev[trmask]]))
                pred=m.predict(Xdev[vamask]);oy.extend(ydev[vamask].tolist());op.extend(pred.tolist());scores.append(float(f1_score(ydev[vamask],pred,average='macro')))
            cv[name]={'fold_macro_f1':scores,'oof_macro_f1':float(f1_score(oy,op,average='macro')),'oof_balanced_accuracy':float(balanced_accuracy_score(oy,op))}
        selected=max(cv,key=lambda n:cv[n]['oof_macro_f1']);model=dict(candidates(a.seed))[selected]
        model.fit(np.concatenate([Xapt,Xdev]),np.concatenate([yapt,ydev]));test_metrics=score_report(ytest,model.predict(Xtest),classes)
        validation_metrics=cv[selected];train_count=len(apt)+len(dev);val_count=len(dev);test_count=len(test)
    else:
        tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];te=[r for r in rows if r['split']=='test']
        if (len(tr),len(va),len(te))!=(75,22,24):raise ValueError(f'unexpected interaction splits: {(len(tr),len(va),len(te))}')
        Xtr,ytr=build_matrix(tr,a.task,classes);Xva,yva=build_matrix(va,a.task,classes);Xte,yte=build_matrix(te,a.task,classes);cv={}
        for name,proto in candidates(a.seed):
            m=proto.__class__(**proto.get_params());m.fit(Xtr,ytr);cv[name]=score_report(yva,m.predict(Xva),classes)
        selected=max(cv,key=lambda n:cv[n]['macro_f1']);model=dict(candidates(a.seed))[selected]
        model.fit(np.concatenate([Xtr,Xva]),np.concatenate([ytr,yva]));test_metrics=score_report(yte,model.predict(Xte),classes)
        validation_metrics=cv[selected];train_count=len(tr);val_count=len(va);test_count=len(te)
    mp=a.run/'model.pkl'
    with mp.open('wb') as f:pickle.dump({'task':a.task,'classes':classes,'classifier':model,'feature_version':'prs-skeleton-statistics-v1'},f,protocol=pickle.HIGHEST_PROTOCOL)
    report={'status':'AUXILIARY_RESEARCH_TESTED_NOT_AGGRESSION','task':a.task,'source':'PRS-Group28-data','manifest':str(a.manifest),'dataset_root':str(a.dataset_root),
      'license':'CC BY 4.0 annotations/skeletons; APT-36K train skeletons retain original research terms; video redistribution prohibited; non-commercial research only.',
      'selected_model':selected,'validation_or_oof':validation_metrics,'candidate_scores':cv,'train_clips':train_count,'validation_clips':val_count,'test_clips':test_count,
      'test_metrics':test_metrics,'test_evaluated':True,'test_used_for_model_selection':False,'deployment_eligible':False,'deployment':'NOT_DEPLOYED',
      'model_checkpoint':str(mp),'model_sha256':hashlib.sha256(mp.read_bytes()).hexdigest(),
      'notes':'Behaviour and interaction context models only. No aggression labels exist in this dataset; these outputs are not threat predictions.'}
    (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PRS_SKELETON_TRAINING_COMPLETE',json.dumps({'task':a.task,'selected_model':selected,'validation':validation_metrics,'test':test_metrics}),flush=True)
if __name__=='__main__':main()
