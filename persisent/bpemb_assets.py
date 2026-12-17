"""Retrieve the official Persian BPEmb configuration and check the binary header.
No pretrained assets are bundled or redistributed by this repository.
"""
from __future__ import annotations
import argparse
import json
import pathlib
import math
import struct
import shutil
import tarfile
import urllib.request
from .prepare import sha256

BASE="https://bpemb.h-its.org/fa/"
MODEL="fa.wiki.bpe.vs200000.model"
ARCHIVE="fa.wiki.bpe.vs200000.d100.w2v.bin.tar.gz"
MEMBER="data/fa/fa.wiki.bpe.vs200000.d100.w2v.bin"
FILES={MODEL:"6539cd99ddc87ec809d98141e52e08fea32318c581085e812a6c9800659d05b6",ARCHIVE:"006624cf74c6a982b6bcadb94499b785a8eb6684f6735ac8d11d7029f54b473f"}

def fetch(name, root):
    path=root/name
    if not path.exists():
        tmp=path.with_suffix(path.suffix+".partial")
        try:
            with urllib.request.urlopen(BASE+name,timeout=120) as r,tmp.open("wb") as o:
                shutil.copyfileobj(r,o,1024*1024)
            if sha256(tmp)!=FILES[name]:raise ValueError("Upstream checksum changed: "+name)
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
    if sha256(path)!=FILES[name]:raise ValueError("Local checksum mismatch: "+name)
    return path

def validate_tokenizer(model, vector):
    """Validate every word2vec row against the SentencePiece piece-ID order."""
    import sentencepiece as spm
    proc=spm.SentencePieceProcessor(model_file=str(model))
    if proc.get_piece_size()!=200000:raise ValueError("Unexpected tokenizer vocabulary")
    with vector.open("rb") as f:
        if f.readline(100)!=b"200000 100\n":raise ValueError("Bad embedding header")
        for i in range(200000):
            b=f.read(1)
            while b in (b"\n",b"\r"):b=f.read(1)
            if not b:raise EOFError("Missing vector row")
            word=bytearray(b)
            while (c:=f.read(1))!=b" ":
                if not c or len(word)>1024:raise ValueError("Invalid binary token")
                word+=c
            if word.decode("utf-8")!=proc.id_to_piece(i):raise ValueError(f"Misaligned embedding row {i}")
            data=f.read(400)
            if len(data)!=400 or not all(math.isfinite(x) for x in struct.unpack("<100f",data)):
                raise ValueError(f"Invalid vector row {i}")
        if f.read().strip():raise ValueError("Unexpected trailing vector data")
    for sentence in ("این کتاب بسیار خوب است","از این محصول خوشم نیامد","این یک نمونهٔ دری است"):
        ids=proc.encode(sentence,out_type=int)
        if not ids or not all(0<=i<200000 for i in ids):raise ValueError("Invalid tokenizer output")
    return {"sentencepiece_version":spm.__version__,"pieces":proc.get_piece_size(),"aligned_finite_rows":200000,"unk_id":proc.unk_id(),"pad_id":proc.pad_id(),"bos_id":proc.bos_id(),"eos_id":proc.eos_id(),"synthetic_tokenizer_checks":3}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=pathlib.Path,default=pathlib.Path("data/local/bpemb"))
    p.add_argument("--validate-tokenizer",action="store_true",help="Validate all vector rows; requires sentencepiece")
    args=p.parse_args(argv);root=args.output;root.mkdir(parents=True,exist_ok=True)
    model=fetch(MODEL,root);archive=fetch(ARCHIVE,root)
    vector=root/pathlib.PurePosixPath(MEMBER).name
    with tarfile.open(archive,"r:gz") as tf:
        m=tf.getmember(MEMBER)
        if not m.isfile() or m.size>100_000_000:raise ValueError("Unexpected BPEmb member")
        f=tf.extractfile(m)
        if f is None or f.readline(100)!=b"200000 100\n":raise ValueError("Unexpected embedding header")
        # Reopen exact member and write a regular file; no tar path extraction.
        tmp=vector.with_suffix(".partial")
        try:
            with tf.extractfile(m) as inp,tmp.open("wb") as out:shutil.copyfileobj(inp,out,1024*1024)
            if tmp.stat().st_size!=m.size:raise ValueError("Truncated vector file")
            tmp.replace(vector)
        finally:tmp.unlink(missing_ok=True)
    manifest={"language":"fa","vocab_size":200000,"dimensions":100,"source":"https://bpemb.h-its.org/fa/","license_scope_note":"Package is MIT-licensed; redistribution terms for pretrained assets are not established here. Download from upstream for research, do not bundle.","assets":{n:{"url":BASE+n,"sha256":h,"bytes":(root/n).stat().st_size} for n,h in FILES.items()},"vector_file":{"name":vector.name,"sha256":sha256(vector),"bytes":vector.stat().st_size},"validation":"Archive and model file hashes match acquired upstream artifacts; exact word2vec binary header inspected; tokenizer runtime validation handled separately."}
    if args.validate_tokenizer:manifest["runtime_validation"]=validate_tokenizer(model,vector)
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
