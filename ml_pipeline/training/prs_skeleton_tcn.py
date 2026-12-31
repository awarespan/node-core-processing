"""Independent motion-aware TCN for PRS dog-behaviour skeleton sequences."""
import argparse,csv,json,hashlib,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score,balanced_accuracy_score
from ml_pipeline.training.prs_skeleton_behavior import read_rows,score_report,DOG_CLASSES

def sequence_features(path,target_frames=32):
    z=np.load(path,allow_pickle=False);s=z['skeletons'][1].astype(np.float32);b=z['boxes'][1].astype(np.float32);size=z['image_size'].astype(np.float32)
    T=len(s);x1,y1,x2,y2,score=np.nan_to_num(b).T;bw=np.maximum(x2-x1,1.);bh=np.maximum(y2-y1,1.);mask=(score>.05).astype(np.float32)
    conf=np.clip(np.nan_to_num(s[:,:,2]),0,1)*mask[:,None]
    x=np.where(conf>.05,(s[:,:,0]-x1[:,None])/bw[:,None],0.);y=np.where(conf>.05,(s[:,:,1]-y1[:,None])/bh[:,None],0.)
    vx=np.diff(x,axis=0,prepend=x[:1]);vy=np.diff(y,axis=0,prepend=y[:1])
    cx=((x1+x2)/2)/max(float(size[0]),1);cy=((y1+y2)/2)/max(float(size[1]),1);wn=bw/max(float(size[0]),1);hn=bh/max(float(size[1]),1)
    vcx=np.diff(cx,prepend=cx[:1]);vcy=np.diff(cy,prepend=cy[:1])
    frame=np.concatenate([x,y,conf,vx,vy,np.stack([cx,cy,wn,hn,score],1),vcx[:,None],vcy[:,None],mask[:,None]],axis=1)
    old=np.linspace(0,1,T);new=np.linspace(0,1,target_frames)
    out=np.stack([np.interp(new,old,frame[:,j]) for j in range(frame.shape[1])],axis=1)
    return np.nan_to_num(out,nan=0.,posinf=0.,neginf=0.).astype(np.float32)

class TCNBlock(nn.Module):
    def __init__(self,cin,cout,dilation,drop=.25):
        super().__init__();pad=dilation
        self.net=nn.Sequential(nn.Conv1d(cin,cout,3,padding=pad,dilation=dilation),nn.BatchNorm1d(cout),nn.GELU(),nn.Dropout(drop),nn.Conv1d(cout,cout,3,padding=pad,dilation=dilation),nn.BatchNorm1d(cout))
        self.skip=nn.Identity() if cin==cout else nn.Conv1d(cin,cout,1)
        self.act=nn.GELU()
    def forward(self,x):return self.act(self.net(x)+self.skip(x))

class MotionTCN(nn.Module):
    def __init__(self,channels,num_classes):
        super().__init__();self.blocks=nn.Sequential(TCNBlock(channels,64,1),TCNBlock(64,64,2),TCNBlock(64,128,4),TCNBlock(128,128,8))
        self.head=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(128,64),nn.GELU(),nn.Dropout(.35),nn.Linear(64,num_classes))
    def forward(self,x):return self.head(self.blocks(x))

def load_rows(root,manifest):
    rows=[r for r in read_rows(manifest) if r.get('valid')=='1' and r.get('behavior_label') in DOG_CLASSES]
    for r in rows:
        if r['split']=='train':p=root/'data/skeletons_generated_APT'/f"{r['clip_id']}.npz"
        else:p=root/'data/skeletons_generated'/f"dog_{r['clip_id']}.npz"
        if not p.is_file():raise FileNotFoundError(p)
        r['_path']=str(p);r['_y']=DOG_CLASSES.index(r['behavior_label'])
    return rows
def fit_fold(Xtr,ytr,Xva,yva,seed,save_path,epochs=80,patience=15):
    torch.manual_seed(seed);torch.set_num_threads(4)
    mean=Xtr.mean(axis=(0,1),keepdims=True);std=Xtr.std(axis=(0,1),keepdims=True);std=np.where(std<1e-4,1.,std)
    A=((Xtr-mean)/std).transpose(0,2,1).astype(np.float32);B=((Xva-mean)/std).transpose(0,2,1).astype(np.float32)
    ds=TensorDataset(torch.from_numpy(A),torch.from_numpy(ytr.astype(np.int64)))
    loader=DataLoader(ds,batch_size=16,shuffle=True,num_workers=0)
    counts=np.bincount(ytr,minlength=len(DOG_CLASSES));weights=len(ytr)/(len(DOG_CLASSES)*np.maximum(counts,1))
    model=MotionTCN(A.shape[1],len(DOG_CLASSES));opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32));best=-1.;best_epoch=0;best_state=None;wait=0
    xb=torch.from_numpy(B)
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        for xx,yy in loader:
            xx=xx.clone();noise=torch.randn_like(xx[:,0:34,:])*.012;xx[:,0:34,:]+=noise;xx[:,51:85,:]+=torch.randn_like(xx[:,51:85,:])*.01
            # Randomly hide a few joints/frames to reduce dependence on one detector response.
            if torch.rand(1).item()<.5:
                j=int(torch.randint(0,17,(1,)).item());xx[:,[j,17+j,34+j,51+j,68+j],:]=0
            if torch.rand(1).item()<.35:
                t=int(torch.randint(0,xx.shape[-1],(1,)).item());xx[:,:,t]=0
            opt.zero_grad(set_to_none=True);logits=model(xx);loss=loss_fn(logits,yy);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():probs=torch.softmax(model(xb),dim=1).cpu().numpy()
        pred=probs.argmax(1);score=float(f1_score(yva,pred,average='macro'))
        print('EPOCH',epoch,'train_loss',round(float(np.mean(losses)),4),'val_macro_f1',round(score,4),flush=True)
        if score>best+1e-5:
            best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};wait=0
        else:
            wait+=1
            if wait>=patience:break
    if best_state is None:raise RuntimeError('no valid TCN checkpoint')
    torch.save({'state_dict':best_state,'mean':mean,'std':std,'best_epoch':best_epoch,'best_val_macro_f1':best},save_path)
    model.load_state_dict(best_state);model.eval()
    with torch.no_grad():probs=torch.softmax(model(xb),dim=1).cpu().numpy()
    return {'state_dict':best_state,'mean':mean,'std':std,'best_epoch':best_epoch,'best_val_macro_f1':best},probs

def predict_fold(checkpoint,X):
    mean=checkpoint['mean'];std=checkpoint['std'];A=((X-mean)/std).transpose(0,2,1).astype(np.float32)
    model=MotionTCN(A.shape[1],len(DOG_CLASSES));model.load_state_dict(checkpoint['state_dict']);model.eval()
    with torch.no_grad():return torch.softmax(model(torch.from_numpy(A)),dim=1).cpu().numpy()
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=80);p.add_argument('--patience',type=int,default=15);p.add_argument('--seed-base',type=int,default=28)
    a=p.parse_args()
    if a.run.exists():raise FileExistsError(a.run)
    a.run.mkdir(parents=True);torch.set_num_threads(4);np.random.seed(a.seed_base)
    rows=load_rows(a.dataset_root,a.manifest);print('EXTRACTING_SEQUENCES',len(rows),flush=True)
    X=np.stack([sequence_features(Path(r['_path'])) for r in rows]);y=np.asarray([r['_y'] for r in rows],np.int64)
    apt_idx=np.array([i for i,r in enumerate(rows) if r['split']=='train']);dev_idx=np.array([i for i,r in enumerate(rows) if r['split']=='dev']);test_idx=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
    if (len(apt_idx),len(dev_idx),len(test_idx))!=(31,137,33):raise ValueError('unexpected official split counts')
    folds=sorted({int(rows[i]['cv_fold']) for i in dev_idx});oof=np.zeros((len(dev_idx),len(DOG_CLASSES)),np.float32);dev_position={idx:j for j,idx in enumerate(dev_idx)};test_probs=np.zeros((len(test_idx),len(DOG_CLASSES)),np.float32);fold_reports=[];ensemble=[]
    for fold in folds:
        val_idx=np.array([i for i in dev_idx if int(rows[i]['cv_fold'])==fold]);train_idx=np.array([i for i in dev_idx if int(rows[i]['cv_fold'])!=fold]);tr=np.concatenate([apt_idx,train_idx])
        cp,probs=fit_fold(X[tr],y[tr],X[val_idx],y[val_idx],a.seed_base+fold,a.run/f'fold_{fold}.pt',a.epochs,a.patience)
        for i,prob in zip(val_idx,probs):oof[dev_position[i]]=prob
        test_probs+=predict_fold(cp,X[test_idx])/len(folds);ensemble.append(cp)
        fold_reports.append({'fold':fold,'train_clips':len(tr),'validation_clips':len(val_idx),'best_epoch':cp['best_epoch'],'best_validation_macro_f1':cp['best_val_macro_f1']})
    oof_metrics=score_report(y[dev_idx],oof.argmax(1),DOG_CLASSES);test_metrics=score_report(y[test_idx],test_probs.argmax(1),DOG_CLASSES)
    model_path=a.run/'model.pt';torch.save({'architecture':'motion_tcn_v1','classes':DOG_CLASSES,'target_frames':32,'input_channels':93,'folds':ensemble},model_path)
    import csv as _csv
    with (a.run/'oof_predictions.csv').open('w',newline='') as f:
        w=_csv.writer(f);w.writerow(['clip_id','true_label','predicted_label'])
        for i,prob in zip(dev_idx,oof):w.writerow([rows[i]['clip_id'],DOG_CLASSES[y[i]],DOG_CLASSES[int(prob.argmax())]])
    with (a.run/'test_predictions.csv').open('w',newline='') as f:
        w=_csv.writer(f);w.writerow(['clip_id','true_label','predicted_label'])
        for i,prob in zip(test_idx,test_probs):w.writerow([rows[i]['clip_id'],DOG_CLASSES[y[i]],DOG_CLASSES[int(prob.argmax())]])
    report={'status':'AUXILIARY_RESEARCH_TESTED_NOT_AGGRESSION','task':'dog_behaviour_5class','source':'PRS-Group28-data','architecture':'four-block dilated residual temporal convolution network','target_frames':32,'input_channels':93,
      'training_protocol':'5-fold grouped CV; APT skeletons included in every training fold; early stopping on fold validation macro-F1; fold probability ensemble.',
      'train_clips':168,'development_clips':137,'test_clips':33,'folds':fold_reports,'oof_metrics':oof_metrics,'test_metrics':test_metrics,
      'test_evaluated':True,'test_used_for_model_selection':False,'source_test_is_iteratively_used_benchmark':True,'deployment_eligible':False,'deployment':'NOT_DEPLOYED',
      'license':'CC BY 4.0 skeletons/annotations; APT-36K training skeletons retain original research terms; non-commercial research only.',
      'model_checkpoint':str(model_path),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
      'notes':'Behaviour context only; the dataset has no aggression labels. The authors warn their 33-clip test benchmark was used iteratively, so this is not an unbiased one-shot estimate.'}
    (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PRS_TCN_COMPLETE',json.dumps({'oof':oof_metrics,'test':test_metrics,'folds':fold_reports}),flush=True)
if __name__=='__main__':main()
