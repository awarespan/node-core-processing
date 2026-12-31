"""Video-group-aware MobileNet dog-emotion research classifier for DogEmo VP face crops."""
import argparse,csv,json,random,copy,hashlib
from pathlib import Path
from collections import Counter
import numpy as np,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from torchvision.models import mobilenet_v3_large,MobileNet_V3_Large_Weights
from PIL import Image
from sklearn.metrics import f1_score,balanced_accuracy_score
from ml_pipeline.training.prs_skeleton_behavior import score_report

CLASSES=['anticipation','fear','frustration','happiness','relaxed']
MEAN=(.485,.456,.406);STD=(.229,.224,.225)

def read_manifest(path,root):
    rows=list(csv.DictReader(open(path,encoding='utf-8-sig')))
    for r in rows:
        r['_path']=str(root/r['path']);r['_y']=CLASSES.index(r['label'])
        if not Path(r['_path']).is_file():raise FileNotFoundError(r['_path'])
    return rows

def split_by_video(rows,seed=42,val_fraction=.2):
    train=[r for r in rows if r['split']=='train'];test=[r for r in rows if r['split']=='test'];val_ids=set();rng=random.Random(seed)
    for c in CLASSES:
        ids=sorted({r['video_id'] for r in train if r['label']==c})
        if c=='relaxed' or len(ids)<3:continue
        n=max(1,round(len(ids)*val_fraction));val_ids.update(rng.sample(ids,n))
    tr=[r for r in train if r['video_id'] not in val_ids];va=[r for r in train if r['video_id'] in val_ids]
    if not va or len({r['label'] for r in va})<4:raise ValueError('group validation split lacks class coverage')
    if {r['video_id'] for r in tr}&{r['video_id'] for r in va}:raise ValueError('train/validation video leakage')
    if ({r['video_id'] for r in tr}|{r['video_id'] for r in va})&{r['video_id'] for r in test}:raise ValueError('official test video leakage')
    return tr,va,test,sorted(val_ids)

class ImageRows(Dataset):
    def __init__(self,rows,transform):self.rows=rows;self.transform=transform
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['_path']) as im:x=self.transform(im.convert('RGB'))
        return x,int(r['_y'])

def make_transforms():
    tr=transforms.Compose([transforms.Resize(256),transforms.RandomResizedCrop(224,scale=(.78,1.0),ratio=(.9,1.1)),transforms.RandomHorizontalFlip(),transforms.ColorJitter(.12,.12,.12,.04),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    ev=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    return tr,ev
def predict(model,loader):
    model.eval();ys=[];ps=[]
    with torch.no_grad():
        for x,y in loader:
            logits=model(x);ps.append(torch.softmax(logits,1).cpu().numpy());ys.extend(y.numpy().tolist())
    return np.asarray(ys),np.concatenate(ps)

def evaluate(model,loader):
    y,p=predict(model,loader);return score_report(y,p.argmax(1),CLASSES),y,p

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=7);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--limit-train',type=int,default=0);p.add_argument('--limit-val',type=int,default=0);p.add_argument('--limit-test',type=int,default=0)
    a=p.parse_args()
    if a.run.exists():raise FileExistsError(a.run)
    a.run.mkdir(parents=True);torch.set_num_threads(12);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    rows=read_manifest(a.manifest,a.root);tr,va,te,val_ids=split_by_video(rows)
    def limit(rs,n):
        if not n or len(rs)<=n:return rs
        rr=random.Random(42);return sorted(rr.sample(rs,n),key=lambda x:(x['label'],x['video_id'],x['path']))
    tr=limit(tr,a.limit_train);va=limit(va,a.limit_val);te=limit(te,a.limit_test)
    train_counts=Counter(r['label'] for r in tr);present_val=sorted({CLASSES.index(r['label']) for r in va})
    train_tf,eval_tf=make_transforms()
    train_loader=DataLoader(ImageRows(tr,train_tf),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,persistent_workers=a.workers>0,pin_memory=False)
    val_loader=DataLoader(ImageRows(va,eval_tf),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,persistent_workers=a.workers>0,pin_memory=False)
    test_loader=DataLoader(ImageRows(te,eval_tf),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,persistent_workers=a.workers>0,pin_memory=False)
    weights=MobileNet_V3_Large_Weights.DEFAULT;model=mobilenet_v3_large(weights=weights);model.classifier[3]=nn.Linear(model.classifier[3].in_features,len(CLASSES))
    counts=np.array([train_counts.get(c,1) for c in CLASSES],np.float32);cw=np.sqrt(max(1,len(tr))/np.maximum(counts,1));cw=cw/np.mean(cw);cw=np.clip(cw,.5,3.0)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(cw,dtype=torch.float32),label_smoothing=.05)
    opt=torch.optim.AdamW([{'params':model.features.parameters(),'lr':1e-4},{'params':model.classifier.parameters(),'lr':5e-4}],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs);best=-1.;best_epoch=0;best_state=None;wait=0;history=[]
    for epoch in range(1,a.epochs+1):
        model.train();losses=[]
        for x,y in train_loader:
            opt.zero_grad(set_to_none=True);logits=model(x);loss=loss_fn(logits,y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();losses.append(float(loss.item()))
        vy,vp=predict(model,val_loader);vpred=vp.argmax(1);vf=float(f1_score(vy,vpred,labels=present_val,average='macro',zero_division=0));vb=float(balanced_accuracy_score(vy,vpred))
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_macro_f1_present_classes':vf,'val_balanced_accuracy':vb})
        print('EPOCH',epoch,'loss',round(float(np.mean(losses)),4),'val_macro_f1',round(vf,4),'val_balanced',round(vb,4),flush=True)
        if vf>best+1e-5:
            best=vf;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());wait=0
            torch.save({'state_dict':best_state,'classes':CLASSES,'epoch':epoch,'val_macro_f1':best},a.run/'best.pt')
        else:
            wait+=1
            if wait>=a.patience:break
        sched.step()
    if best_state is None:raise RuntimeError('no checkpoint selected')
    model.load_state_dict(best_state)
    test_metrics,ty,tp=evaluate(model,test_loader)
    model_path=a.run/'model.pt';torch.save({'architecture':'torchvision.mobilenet_v3_large','state_dict':best_state,'classes':CLASSES,'input_size':224,'mean':MEAN,'std':STD,'best_epoch':best_epoch},model_path)
    def counts(rs):return dict(Counter(r['label'] for r in rs))
    train_ids=sorted({r['video_id'] for r in tr});val_video_ids=sorted({r['video_id'] for r in va});test_ids=sorted({r['video_id'] for r in te})
    val_y,val_p=predict(model,val_loader);val_macro=float(f1_score(val_y,val_p.argmax(1),labels=present_val,average='macro',zero_division=0))
    report={'status':'RESEARCH_TESTED_DOG_EMOTION_NOT_AGGRESSION','source':'DogEmo VP Face Bounding Box','doi':'10.7910/DVN/B6VROP','license':'CC BY-SA 4.0; attribution and share-alike obligations apply.',
      'architecture':'ImageNet-pretrained MobileNetV3-Large fine-tuned on face crops','train_images':len(tr),'validation_images':len(va),'test_images':len(te),
      'train_video_groups':len(train_ids),'validation_video_groups':len(val_video_ids),'test_video_groups':len(test_ids),'video_id_overlap':0,
      'validation_video_ids':val_video_ids,'class_counts':{'train':counts(tr),'validation':counts(va),'test':counts(te)},
      'validation_macro_f1_present_classes':val_macro,'validation_classes_present':[CLASSES[i] for i in present_val],
      'test_metrics':test_metrics,'test_evaluated':True,'test_used_for_model_selection':False,'deployment_eligible':False,'deployment':'NOT_DEPLOYED',
      'best_epoch':best_epoch,'epochs_run':len(history),'history':history,'model_checkpoint':str(model_path),'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
      'notes':'Emotion proxy only; no aggression labels. VP split is video-disjoint by filename ID, but dog identity disjointness is unknown. Relaxed has only one video in train and one in test; this class is not robustly estimated.'}
    (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.run/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['filename','video_id','true_label','predicted_label'])
        for r,pr in zip(te,tp):w.writerow([Path(r['path']).name,r['video_id'],r['label'],CLASSES[int(pr.argmax())]])
    print('DOGEMO_MOBILENET_COMPLETE',json.dumps({'best_epoch':best_epoch,'validation_macro_f1':val_macro,'test':test_metrics}),flush=True)
if __name__=='__main__':main()
