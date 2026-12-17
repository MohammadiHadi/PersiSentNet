"""Aggregate-only research metrics for Phase 4."""
import numpy as np
from sklearn.metrics import accuracy_score,average_precision_score,classification_report,confusion_matrix,roc_auc_score,roc_curve

def aggregate_metrics(y,prob,threshold=.5):
    y=np.asarray(y);prob=np.asarray(prob)
    if y.shape!=prob.shape or not np.isfinite(prob).all() or set(y)!={0,1}:
        raise ValueError("Invalid scores or labels")
    pred=(prob>=threshold).astype(np.int32)
    fpr,tpr,_=roc_curve(y,prob)
    grid=np.linspace(0.,1.,101)
    # Display-only interpolated aggregate ROC (no row-level predictions or thresholds).
    roc={"fpr":grid.tolist(),"tpr":np.interp(grid,fpr,tpr).tolist(),"approximation":"101-point interpolation for display; AUC exact"}
    return {"examples":len(y),"accuracy":float(accuracy_score(y,pred)),
            "roc_auc":float(roc_auc_score(y,prob)),"average_precision":float(average_precision_score(y,prob)),
            "classification_report":classification_report(y,pred,labels=[0,1],target_names=["negative","positive"],output_dict=True,zero_division=0),
            "confusion_matrix_labels":[0,1],"confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),"roc_curve_display":roc}
