"""E30 M2 benchmark: classical codecs vs. pretrained CompressAI bitstreams."""
from __future__ import annotations
import argparse, csv, io, json, math, platform, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, __version__ as PILLOW_VERSION

EXTS={".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"}
CODECS=("JPEG","JPEG2000","WEBP","AVIF")
_MODEL_CACHE={}
_METRIC_CACHE={}

def read_image(path):
    with Image.open(path) as im: return im.convert("RGB")

def tensor(im, device="cpu"):
    a=np.asarray(im,dtype=np.float32)/255.0
    return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).to(device)

def pad64(im):
    w,h=im.size; W=((w+63)//64)*64; H=((h+63)//64)*64
    a=np.asarray(im)
    if (w,h)!=(W,H): a=np.pad(a,((0,H-h),(0,W-w),(0,0)),mode="edge")
    return Image.fromarray(a.astype(np.uint8)),(w,h)

def psnr(a,b):
    x=np.asarray(a,dtype=np.float64); y=np.asarray(b,dtype=np.float64)
    mse=float(np.mean((x-y)**2))
    return float("inf") if mse==0 else 20*math.log10(255/math.sqrt(mse))

def metrics(a,b):
    out={"ms_ssim":None,"lpips":None,"metric_notes":""}; notes=[]
    try:
        from pytorch_msssim import ms_ssim
        if min(a.size)>=160:
            out["ms_ssim"]=float(ms_ssim(tensor(a),tensor(b),data_range=1.).item())
        else: notes.append("MS-SSIM skipped: minimum image dimension below 160")
    except Exception as e: notes.append(f"MS-SSIM unavailable: {type(e).__name__}: {e}")
    try:
        if "lpips" not in _METRIC_CACHE:
            import lpips
            _METRIC_CACHE["lpips"]=lpips.LPIPS(net="alex").eval()
        with torch.inference_mode():
            out["lpips"]=float(_METRIC_CACHE["lpips"](tensor(a)*2-1,tensor(b)*2-1).item())
    except Exception as e: notes.append(f"LPIPS unavailable: {type(e).__name__}: {e}")
    out["metric_notes"]="; ".join(notes)
    return out

def options(codec,q):
    if codec=="JPEG": return {"quality":q,"optimize":True}
    if codec=="JPEG2000": return {"quality_mode":"rates","quality_layers":[max(1.,100./q)]}
    if codec in ("WEBP","AVIF"): return {"quality":q}
    raise ValueError(codec)

def probe(codec):
    try:
        b=io.BytesIO()
        Image.new("RGB",(16,16),(128,128,128)).save(b,format=codec,**options(codec,75))
        b.seek(0)
        with Image.open(b) as im: im.load(); im.convert("RGB")
        return True,"available"
    except Exception as e: return False,f"{type(e).__name__}: {e}"

def run_classical(im,codec,q,n):
    opts=options(codec,q)
    # Excluded warm-up.
    warm=io.BytesIO(); im.save(warm,format=codec,**opts); warm.seek(0)
    with Image.open(warm) as dec: dec.load(); dec.convert("RGB")
    ets=[]; dts=[]; rec=None; size=0
    for _ in range(n):
        buf=io.BytesIO(); t=time.perf_counter(); im.save(buf,format=codec,**opts)
        ets.append(time.perf_counter()-t); payload=buf.getvalue(); size=len(payload)
        t=time.perf_counter(); buf.seek(0)
        with Image.open(buf) as dec: dec.load(); rec=dec.convert("RGB")
        dts.append(time.perf_counter()-t)
    return rec,size,statistics.fmean(ets),statistics.fmean(dts)

def get_model(name,q,device):
    key=(name,q,str(device))
    if key not in _MODEL_CACHE:
        from compressai.zoo import image_models
        if name not in image_models: raise ValueError(f"Unknown CompressAI image model: {name}")
        t=time.perf_counter()
        model=image_models[name](quality=q,pretrained=True).to(device).eval()
        _MODEL_CACHE[key]=(model,time.perf_counter()-t)
    return _MODEL_CACHE[key]

def run_learned(name,q,im,device,n):
    model,load_s=get_model(name,q,device)
    padded,size=pad64(im); x=tensor(padded,device)
    with torch.inference_mode():
        warm=model.compress(x); model.decompress(warm["strings"],warm["shape"])
    ets=[]; dts=[]; rec=None; byte_count=0
    for _ in range(n):
        with torch.inference_mode():
            t=time.perf_counter(); packed=model.compress(x); ets.append(time.perf_counter()-t)
            strings,shape=packed["strings"],packed["shape"]
            byte_count=sum(len(s) for group in strings for s in group)
            t=time.perf_counter(); decoded=model.decompress(strings,shape); dts.append(time.perf_counter()-t)
    arr=decoded["x_hat"].clamp(0,1).squeeze(0).permute(1,2,0).cpu().numpy()
    arr=np.rint(arr*255).clip(0,255).astype(np.uint8)
    rec=Image.fromarray(arr).crop((0,0,*size))
    return rec,byte_count,statistics.fmean(ets),statistics.fmean(dts),load_s

def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        if r.get("status")=="ok": groups[(r["codec"],r["setting"])].append(r)
    out=[]
    for (codec,setting),items in sorted(groups.items()):
        d={"codec":codec,"setting":setting,"successful_images":len(items)}
        for key in ("bpp","psnr_db","encode_time_s","decode_time_s"):
            d["mean_"+key]=statistics.fmean(float(x[key]) for x in items)
        for key in ("ms_ssim","lpips"):
            vals=[float(x[key]) for x in items if x.get(key) not in (None,"")]
            d["mean_"+key]=statistics.fmean(vals) if vals else None
        out.append(d)
    return out

def plot_rd(summary,outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grouped=defaultdict(list)
        for r in summary: grouped[r["codec"]].append(r)
        if not grouped: return None
        fig,ax=plt.subplots(figsize=(9,6))
        for codec,points in sorted(grouped.items()):
            points.sort(key=lambda x:x["mean_bpp"])
            ax.plot([x["mean_bpp"] for x in points],[x["mean_psnr_db"] for x in points],marker="o",label=codec)
        ax.set(xlabel="Bitrate (bits per pixel)",ylabel="Mean PSNR (dB)",title="Rate–Distortion Comparison")
        ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(outdir/"rate_distortion_psnr.png",dpi=180); plt.close(fig)
        return "rate_distortion_psnr.png"
    except Exception as e: return f"not generated: {type(e).__name__}: {e}"

def main():
    p=argparse.ArgumentParser(description="E30 Milestone 2 codec benchmark")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset",type=Path); g.add_argument("--images",nargs="+",type=Path)
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--classical",nargs="+",choices=CODECS,default=list(CODECS))
    p.add_argument("--models",nargs="*",default=["bmshj2018-hyperprior","mbt2018-mean"])
    p.add_argument("--qualities",nargs="+",type=int,default=[1,2,3,4,5,6])
    p.add_argument("--repetitions",type=int,default=10)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    a=p.parse_args()
    if a.repetitions<1: p.error("--repetitions must be >= 1")
    if any(q<1 or q>100 for q in a.qualities): p.error("qualities must be 1..100")
    if a.models and any(q>8 for q in a.qualities): p.error("CompressAI model qualities must be 1..8")
    if a.device=="cuda" and not torch.cuda.is_available(): p.error("CUDA is unavailable")
    device=torch.device("cuda" if a.device=="cuda" or (a.device=="auto" and torch.cuda.is_available()) else "cpu")
    if a.dataset:
        if not a.dataset.is_dir(): p.error(f"Dataset directory not found: {a.dataset}")
        paths=sorted(x for x in a.dataset.rglob("*") if x.is_file() and x.suffix.lower() in EXTS)
    else: paths=[x for x in a.images if x.is_file()]
    if not paths: p.error("No supported images found")
    # Do not silently turn a missing CompressAI installation into error rows.
    if a.models:
        try:
            from compressai.zoo import image_models
        except Exception as e:
            raise RuntimeError(f"CompressAI is required but cannot be imported: {type(e).__name__}: {e}") from e
        unknown=[m for m in a.models if m not in image_models]
        if unknown: raise RuntimeError(f"Unknown CompressAI model(s): {unknown}")
    a.output.mkdir(parents=True,exist_ok=True)
    availability={c:probe(c) for c in a.classical}
    rows=[]
    for i,path in enumerate(paths,1):
        im=read_image(path); w,h=im.size
        print(f"[{i}/{len(paths)}] {path.name} — {w}x{h}")
        for codec in a.classical:
            available,note=availability[codec]
            if not available:
                rows.append({"image":str(path),"codec":codec,"setting":"","status":"unavailable","notes":note})
                continue
            for q in a.qualities:
                setting=(f"target_compression_ratio={max(1.,100./q):.2f}" if codec=="JPEG2000" else f"quality={q}")
                try:
                    rec,n,et,dt=run_classical(im,codec,q,a.repetitions)
                    rows.append({"image":str(path),"codec":codec,"setting":setting,"status":"ok","width":w,"height":h,
                        "payload_bytes":n,"bpp":n*8/(w*h),"psnr_db":psnr(im,rec),"encode_time_s":et,"decode_time_s":dt,**metrics(im,rec)})
                except Exception as e:
                    rows.append({"image":str(path),"codec":codec,"setting":setting,"status":"error","notes":f"{type(e).__name__}: {e}"})
        for name in a.models:
            for q in a.qualities:
                try:
                    rec,n,et,dt,load_s=run_learned(name,q,im,device,a.repetitions)
                    rows.append({"image":str(path),"codec":name,"setting":f"quality={q}","status":"ok","width":w,"height":h,
                        "payload_bytes":n,"bpp":n*8/(w*h),"psnr_db":psnr(im,rec),"encode_time_s":et,"decode_time_s":dt,
                        "model_load_time_s":load_s,**metrics(im,rec)})
                except Exception as e:
                    rows.append({"image":str(path),"codec":name,"setting":f"quality={q}","status":"error","notes":f"{type(e).__name__}: {e}"})
    csv_path=a.output/"benchmark_results.csv"
    fields=sorted({k for r in rows for k in r})
    with csv_path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    summary=aggregate(rows)
    if summary:
        with (a.output/"benchmark_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    plot=plot_rd(summary,a.output)
    counts=Counter(r["status"] for r in rows)
    try:
        import compressai
        ca_version=getattr(compressai,"__version__","unknown")
    except Exception: ca_version=None
    metadata={"python":platform.python_version(),"platform":platform.platform(),"pillow":PILLOW_VERSION,
        "numpy":np.__version__,"torch":torch.__version__,"compressai":ca_version,"device":str(device),
        "cuda_available":torch.cuda.is_available(),"image_count":len(paths),"qualities":a.qualities,
        "classical_codecs":a.classical,"learned_models":a.models,"repetitions":a.repetitions,
        "timing":"One warm-up excluded; mean of repeated encode/decode timings for both codec families; model loading separate.",
        "learned_bpp":"Actual CompressAI entropy-coded strings; payload-only, external container/header overhead excluded.",
        "status_counts":dict(counts),"rate_distortion_plot":plot}
    (a.output/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    (a.output/"benchmark_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(f"Saved {len(rows)} rows to {csv_path.resolve()}")
    print(f"Status counts: {dict(counts)}")
    if counts.get("error",0):
        print("Benchmark incomplete: inspect error notes in benchmark_results.csv.",file=sys.stderr)
        return 2
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except RuntimeError as exc:
        print(f"FATAL: {exc}",file=sys.stderr); raise SystemExit(2)
