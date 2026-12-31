"""OOF-weighted fusion of PRS geometry ExtraTrees and motion TCN dog behaviour models."""
import argparse,csv,json,pickle,hashlib
from pathlib import Path
import numpy as np,torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score,balanced_accuracy_score
from ml_pipeline.training.prs_skeleton_behavior import load_task_rows,build_matrix,score_report,DOG_CLASSES
from ml_pipeline.training.prs_skeleton_tcn import sequence_features,predict_fold

def run(root,manifest,tcn_path,out):
    rows,classes=load_task_rows(root,manifest,'dog_behavior')
    Xg,yg=build_matrix(rows,'dog_behavior',classes);Xs=np.stack([sequence_features(Path(r['_path'])) for r in rows])
    apt=np.array([i for i,r in enumerate(rows) if r['split']=='train']);dev=np.array([i for i,r in enumerate(rows) if r['split']=='dev']);test=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
    tcn=torch.load(tcn_path,map_location='cpu',weights_only=False)['folds'];toof=np.zeros((len(dev),5),np.float32);ttest=np.zeros((len(test),5),np.float32);goof=np.zeros_like(toof);gtest=np.zeros_like(ttest);gmodels=[];pos={i:j for j,i in enumerate(dev)}
    for fold in range(5):
        va=np.array([i for i in dev if int(rows[i]['cv_fold'])==fold]);tr=np.concatenate([apt,np.array([i for i in dev if int(rows[i]['cv_fold'])!=fold])])
        cp=tcn[fold];pv=predict_fold(cp,Xs[va]);pt=predict_fold(cp,Xs[test]);
        for i,q in zip(va,pv):toof[pos[i]]=q
        ttest+=pt/5
        model=ExtraTreesClassifier(n_estimators=600,max_features=.5,min_samples_leaf=2,class_weight='balanced',n_jobs=2,random_state=42+fold)
        model.fit(Xg[tr],yg[tr]);gmodels.append(model)
        for i,q in zip(va,model.predict_proba(Xg[va])):goof[pos[i]]=q
        gtest+=model.predict_proba(Xg[test])/5
    return rows,yg,dev,test,toof,ttest,goof,gtest,gmodels,tcn
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--tcn-model',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    if a.run.exists():raise FileExistsError(a.run)
    a.run.mkdir(parents=True);rows,y,dev,test,tp,tt,gp,gt,gmodels,tcn=run(a.dataset_root,a.manifest,a.tcn_model,a.run)
    candidates=[]
    for w in np.linspace(0,1,21):
        pred=(w*tp+(1-w)*gp).argmax(1);candidates.append({'tcn_weight':float(w),'macro_f1':float(f1_score(y[dev],pred,average='macro')),'balanced_accuracy':float(balanced_accuracy_score(y[dev],pred))})
    best=max(candidates,key=lambda x:(x['macro_f1'],x['balanced_accuracy']));w=best['tcn_weight']
    classes=DOG_CLASSES;test_prob=w*tt+(1-w)*gt;test_metrics=score_report(y[test],test_prob.argmax(1),classes)
    base={'tcn_oof':score_report(y[dev],tp.argmax(1),classes),'geometry_oof':score_report(y[dev],gp.argmax(1),classes),
          'tcn_test':score_report(y[test],tt.argmax(1),classes),'geometry_test':score_report(y[test],gt.argmax(1),classes)}
    bundle={'classes':classes,'tcn_weight':w,'tcn_folds':tcn,'geometry_folds':gmodels,'feature_version':'prs-skeleton-statistics-v1','tcn_model_path':str(a.tcn_model)}
    mp=a.run/'fused_model.pkl'
    with mp.open('wb') as f:pickle.dump(bundle,f,protocol=pickle.HIGHEST_PROTOCOL)
    report={'status':'AUXILIARY_RESEARCH_FUSION_TESTED_NOT_AGGRESSION','task':'dog_behaviour_5class','selected_tcn_weight':w,'selected_geometry_weight':1-w,
      'weight_selection':'21-point grid selected only on 5-fold OOF predictions; official test untouched.',
      'oof_weight_grid':candidates,'baseline_metrics':base,'test_metrics':test_metrics,'test_evaluated':True,'test_used_for_model_selection':False,
      'source_test_is_iteratively_used_benchmark':True,'deployment_eligible':False,'deployment':'NOT_DEPLOYED','test_clips':len(test),
      'model_checkpoint':str(mp),'model_sha256':hashlib.sha256(mp.read_bytes()).hexdigest(),
      'notes':'Fusion combines temporal pose dynamics with geometry features. It predicts five ordinary behaviour classes only; no aggression labels exist in this dataset.'}
    (a.run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    with (a.run/'test_predictions.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['clip_id','true_label','predicted_label'])
        for i,pr in zip(test,test_prob):wr.writerow([rows[i]['clip_id'],classes[y[i]],classes[int(pr.argmax())]])
    print('PRS_FUSION_COMPLETE',json.dumps({'weight':w,'oof_macro_f1':best['macro_f1'],'test':test_metrics}),flush=True)
if __name__=='__main__':main()
