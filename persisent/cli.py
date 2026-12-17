"""Train, evaluate and predict with the current PersiSentNet implementation."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json, platform, time
from pathlib import Path
import numpy as np
from .dataset import load_split, require_disjoint, model_texts, oversample_indices
from .prepare import sha256

def save_json(path, obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def runtime(device):
    import tensorflow as tf
    from tensorflow import keras
    if device=="cpu":
        tf.config.set_visible_devices([],"GPU")
    elif not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("No GPU detected; no silent CPU fallback. Use --device cpu if intended.")
    return tf,keras

def dataset_of(tf,x,y,c,training=False):
    ds=tf.data.Dataset.from_tensor_slices((x,y))
    if training:
        ds=ds.shuffle(len(x),seed=c.seed,reshuffle_each_iteration=True)
    options=tf.data.Options()
    options.threading.private_threadpool_size=1
    options.threading.max_intra_op_parallelism=1
    options.deterministic=True
    return ds.batch(c.batch_size).with_options(options).prefetch(1)

def tokens(split,tok,unit):
    return tok.encode(model_texts(split["texts"],unit)),split["labels"]

def train(a):
    tf,keras=runtime(a.device)
    from .paper_model import Config,build_paper_model
    from .tokenizer import BPEmbTokenizer,VECTOR_SHA
    from .experiment_metrics import aggregate_metrics
    root=a.output
    if root.exists():
        raise FileExistsError("Choose a new run directory; existing evidence will not be overwritten.")
    tr,va=load_split(a.train),load_split(a.validation)
    require_disjoint(tr,va)
    c=Config(max_len=256 if a.input_unit=="words" else 60,seed=a.seed,epochs=a.epochs,
             dropout=.4 if a.architecture=="prose" else .2,freeze_embedding=a.embedding=="frozen")
    second=128 if a.architecture=="prose" else 0
    tok=BPEmbTokenizer(a.assets,c.max_len)
    x,y=tokens(tr,tok,a.input_unit);vx,vy=tokens(va,tok,a.input_unit)
    if a.oversample:
        idx=oversample_indices(y,c.seed);x,y=x[idx],y[idx]
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(c.seed)
    model=build_paper_model(tok.load_embeddings(),c,second_gru_units=second)
    root.mkdir(parents=True,exist_ok=False)
    meta={"status":"training","config":c.to_dict(),"architecture":a.architecture,
          "second_gru_units":second,"input_unit":a.input_unit,"oversampling":a.oversample,
          "train_sha256":tr["sha256"],"validation_sha256":va["sha256"],
          "train_rows":len(tr["labels"]),"effective_train_rows":len(y),"validation_rows":len(vy),
          "tokenizer_sha256":tok.model_hash,"embedding_sha256":VECTOR_SHA,
          "selection":"minimum validation loss; fixed threshold; no test data read",
          "software":{"python":platform.python_version(),"tensorflow":tf.__version__,"keras":keras.__version__},
          "device":a.device,"gpus":[x.name for x in tf.config.list_logical_devices("GPU")]}
    save_json(root/"run.json",meta)
    start=time.monotonic()
    valid=dataset_of(tf,vx,vy,c)
    history=model.fit(dataset_of(tf,x,y,c,True),validation_data=valid,epochs=c.epochs,shuffle=False,
        callbacks=[keras.callbacks.ModelCheckpoint(str(root/"best.keras"),monitor="val_loss",mode="min",save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor="val_loss",mode="min",patience=c.patience),
                   keras.callbacks.CSVLogger(str(root/"history.csv"))],verbose=2)
    if not np.isfinite(history.history["val_loss"]).all() or not (root/"best.keras").is_file():
        raise RuntimeError("No valid checkpoint.")
    best=keras.models.load_model(root/"best.keras",compile=False,safe_mode=True)
    scores=aggregate_metrics(vy,best.predict(valid,verbose=0).reshape(-1),c.threshold)
    save_json(root/"validation_metrics.json",scores)
    meta.update(status="complete",epochs_completed=len(history.epoch),
                best_epoch=int(np.argmin(history.history["val_loss"]))+1,
                checkpoint_sha256=sha256(root/"best.keras"),elapsed_seconds=time.monotonic()-start)
    save_json(root/"run.json",meta)
    print(json.dumps({k:scores[k] for k in ("accuracy","roc_auc","average_precision")},indent=2))

def load_run(a):
    _,keras=runtime(a.device)
    from . import paper_model
    from .tokenizer import BPEmbTokenizer,VECTOR_SHA
    m=json.loads((a.run/"run.json").read_text())
    if m["status"]!="complete":
        raise ValueError("Training did not complete.")
    c=paper_model.Config(**m["config"])
    tok=BPEmbTokenizer(a.assets,c.max_len)
    if tok.model_hash!=m["tokenizer_sha256"] or m["embedding_sha256"]!=VECTOR_SHA:
        raise ValueError("Tokenizer or embedding identity mismatch.")
    p=a.run/"best.keras"
    if sha256(p)!=m["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch.")
    return m,c,tok,keras.models.load_model(p,compile=False,safe_mode=True)

def evaluate(a):
    from .experiment_metrics import aggregate_metrics
    result=a.run/"test_metrics.json"
    if result.exists():
        raise FileExistsError("This run already has test metrics. Do not repeatedly tune on the holdout.")
    m,c,tok,model=load_run(a)
    tr,va,te=map(load_split,[a.train,a.validation,a.test])
    if tr["sha256"]!=m["train_sha256"] or va["sha256"]!=m["validation_sha256"]:
        raise ValueError("Training/validation partition differs from the saved run.")
    require_disjoint(tr,va,te)
    x,y=tokens(te,tok,m["input_unit"])
    scores=aggregate_metrics(y,model.predict(x,batch_size=c.batch_size,verbose=0).reshape(-1),c.threshold)
    scores.update(test_sha256=te["sha256"],checkpoint_sha256=m["checkpoint_sha256"])
    save_json(result,scores)
    print(json.dumps({k:scores[k] for k in ("accuracy","roc_auc","average_precision")},indent=2))

def predict(a):
    m,c,tok,model=load_run(a)
    x=tok.encode(model_texts(a.text,m["input_unit"]))
    p=model.predict(x,batch_size=c.batch_size,verbose=0).reshape(-1)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid probability.")
    print(json.dumps([{"positive_probability":float(s),"label":int(s>=c.threshold)} for s in p],indent=2))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for command,func in (("train",train),("evaluate",evaluate),("predict",predict)):
        q=sub.add_parser(command)
        q.add_argument("--assets",type=Path,default=Path("data/local/bpemb"))
        q.add_argument("--device",choices=("cpu","gpu"),default="cpu")
        if command in ("train","evaluate"):
            q.add_argument("--train",type=Path,required=True)
            q.add_argument("--validation",type=Path,required=True)
        if command=="train":
            q.add_argument("--output",type=Path,required=True)
            q.add_argument("--architecture",choices=("figure","prose"),default="prose")
            q.add_argument("--embedding",choices=("frozen","trainable"),default="trainable")
            q.add_argument("--input-unit",choices=("words","subwords"),default="words")
            q.add_argument("--oversample",action="store_true")
            q.add_argument("--seed",type=int,default=2000)
            q.add_argument("--epochs",type=int,choices=range(1,51),default=50,metavar="1..50")
        else:
            q.add_argument("--run",type=Path,required=True)
            if command=="evaluate":
                q.add_argument("--test",type=Path,required=True)
            else:
                q.add_argument("text",nargs="+")
        q.set_defaults(func=func)
    a=p.parse_args(argv); a.func(a)

if __name__=="__main__":
    main()
