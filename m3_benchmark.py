"""E30 M3 benchmark: rate-controlled, per-image matched comparison.

The M2 runner evaluated every codec on a fixed quality grid, which produced two
problems for cross-codec analysis: (1) the grids are not aligned in rate, so the
aggregate RD curves are only compared after interpolation, and (2) the classical
grids (JPEG/WebP/AVIF qualities 1..6) never reached the 0.25-0.70 bpp band where
the learned codecs operate.  This runner implements an explicit rate-control
stage for the classical codecs and records everything needed for an honest
matched-rate analysis:

* each classical encode is steered to a target bits-per-pixel value;
* the achieved rate, the relative error, the number of rate probes and whether
  the codec hit a parameterisation boundary are written per row;
* learned codecs cannot be steered without retraining, so they are measured on
  their native quality lattice and marked ``protocol=learned_grid``.  Per-image
  interpolation of those points is done by the analysis script, not here.

Rate-control parameterisations
------------------------------
JPEG        fractional quality 1..100 mapped to quantisation tables with the
            libjpeg scaling rule (so q=6 is byte-identical to Pillow's
            ``quality=6``, while q=6.4 is reachable), holding 4:2:0 chroma.
JPEG 2000   target compression ratio, refined multiplicatively (continuous).
WebP/AVIF   integer quality 0..100 only - the reachable rate lattice is coarse,
            so the closest lattice point and its error are reported.

Every accepted row is a real encode/decode round trip; nothing is modelled.
"""
from __future__ import annotations
import argparse, csv, io, json, math, platform, random, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, __version__ as PILLOW_VERSION

EXTS={".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"}
CLASSICAL=("JPEG","JPEG2000","WEBP","AVIF")
FIELDS=("image","codec","family","protocol","setting","target_bpp","bpp","epsilon_pct",
    "within_tolerance","search_bound","probes","codec_params","payload_bytes","width","height",
    "psnr_db","ms_ssim","lpips","encode_time_s","decode_time_s","model_load_time_s",
    "status","notes","metric_notes")
_MODEL_CACHE={}
_METRIC_CACHE={}
_QTABLE_BASE=None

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

# ---------------------------------------------------------------------------
# Classical codec parameterisation and rate control
# ---------------------------------------------------------------------------
def jpeg_base_tables():
    """Return Pillow/libjpeg's quality-50 tables, or None if JPEG is unavailable."""
    global _QTABLE_BASE
    if _QTABLE_BASE is None:
        try:
            buf=io.BytesIO(); Image.new("RGB",(16,16),(128,128,128)).save(buf,format="JPEG",quality=50)
            buf.seek(0)
            with Image.open(buf) as probe: _QTABLE_BASE=dict(probe.quantization)
        except Exception:
            return None
    return _QTABLE_BASE or None

def jpeg_qtables(quality):
    """libjpeg's quality->table rule applied to Pillow's own base tables.

    For integer qualities this reproduces Pillow's ``quality=q`` byte for byte;
    fractional qualities give the continuous rate control Pillow does not expose.
    """
    base=jpeg_base_tables()
    if not base: return None
    scale=5000.0/quality if quality<50 else 200.0-2.0*quality
    return [[min(255,max(1,int((v*scale+50)//100))) for v in base[k]] for k in (0,1)]

def classical_params(codec,value):
    if codec=="JPEG":
        tabs=jpeg_qtables(value)
        if tabs is None: return {"quality":int(round(value)),"optimize":True,"subsampling":2}
        return {"qtables":tabs,"optimize":True,"subsampling":2}
    if codec=="JPEG2000": return {"quality_mode":"rates","quality_layers":[float(value)]}
    if codec in ("WEBP","AVIF"): return {"quality":int(value)}
    raise ValueError(codec)

def describe_params(codec,value):
    if codec=="JPEG": return f"quality={float(value):.2f}"
    if codec=="JPEG2000": return f"ratio={float(value):.2f}"
    return f"quality={int(value)}"

def probe_codec(codec):
    try:
        buf=io.BytesIO()
        Image.new("RGB",(16,16),(128,128,128)).save(buf,format=codec,**classical_params(codec,60. if codec!="JPEG2000" else 40.))
        buf.seek(0)
        with Image.open(buf) as im: im.load(); im.convert("RGB")
        return True,"available"
    except Exception as e: return False,f"{type(e).__name__}: {e}"

def encode_classical(im,codec,params):
    buf=io.BytesIO(); im.save(buf,format=codec,**params); return buf.getvalue()

def decode_classical(payload,codec):
    buf=io.BytesIO(payload); buf.seek(0)
    with Image.open(buf) as dec: dec.load(); return dec.convert("RGB")

def rate_of(im,codec,value):
    return len(encode_classical(im,codec,classical_params(codec,value)))*8/(im.size[0]*im.size[1])


def match_rate(im,codec,target,tol,max_probes):
    """Search the codec's own rate knob for the operating point closest to target.

    Returns the chosen parameter value, the achieved bpp, the number of real
    encodes used, the boundary that was hit (if any) and whether the tolerance
    was met.  The search is deterministic: no random starts, no time limits.

    Rate increases with quality for JPEG/WebP/AVIF and decreases with the
    JPEG 2000 compression ratio, so the endpoint probes establish the reachable
    rate interval before any bisection happens.
    """
    best=None  # (abs_rel_error, value, bpp)
    probes=0
    def take(value):
        nonlocal probes,best
        b=rate_of(im,codec,value); probes+=1
        err=abs(b-target)/target
        if best is None or err<best[0]: best=(err,value,b)
        return b,err
    def finish(bound):
        err,value,bpp=best
        return {"value":value,"bpp":bpp,"probes":probes,"bound":bound,
            "epsilon_pct":100.0*err,"within_tolerance":err<=tol}
    if codec=="JPEG2000":
        # ratio r yields roughly 24/r bpp; refine multiplicatively.
        lo,hi=1.0,1000.0
        value=min(hi,max(lo,24.0/target))
        b,err=take(value)
        for _ in range(max_probes-1):
            if err<=tol: break
            value=min(hi,max(lo,value*(b/target)**0.9))
            b,err=take(value)
            if value in (lo,hi) and err>tol: return finish("max" if value==hi else "min")
        return finish("")
    lo,hi=(1.0,100.0) if codec=="JPEG" else (0,100)
    floor,_=take(lo); ceiling,_=take(hi)
    if target<floor: return finish("min")    # codec cannot go that low
    if target>ceiling: return finish("max")  # codec cannot go that high
    if codec=="JPEG":
        while probes<max_probes:
            mid=math.sqrt(lo*hi)  # bisect in log-quality space
            b,err=take(mid)
            if err<=tol: break
            if b>target: hi=mid
            else: lo=mid
    else:
        while lo<=hi and probes<max_probes:
            mid=(lo+hi)//2
            b,_=take(mid)
            if b>target: hi=mid-1
            else: lo=mid+1
        # An integer lattice can miss the tolerance by a few percent, so the
        # immediate neighbours of the best point are checked before giving up.
        if best[0]>tol:
            centre=int(best[1])
            for delta in (1,-1,2,-2):
                if probes>=max_probes: break
                if 0<=centre+delta<=100: take(centre+delta)
    return finish("")

def time_classical(im,codec,value,reps):
    """One excluded warm-up, then mean encode/decode time at the chosen point."""
    params=classical_params(codec,value)
    warm=encode_classical(im,codec,params); decode_classical(warm,codec)
    encode_times=[]; decode_times=[]; payload=None; rec=None
    for _ in range(reps):
        t=time.perf_counter(); payload=encode_classical(im,codec,params); encode_times.append(time.perf_counter()-t)
        t=time.perf_counter(); rec=decode_classical(payload,codec); decode_times.append(time.perf_counter()-t)
    return rec,payload,statistics.fmean(encode_times),statistics.fmean(decode_times)


# ---------------------------------------------------------------------------
# Learned codecs (CompressAI) - measured on the native quality lattice
# ---------------------------------------------------------------------------
def get_model(name,quality,device):
    key=(name,quality,str(device))
    if key not in _MODEL_CACHE:
        from compressai.zoo import image_models
        if name not in image_models: raise ValueError(f"Unknown CompressAI image model: {name}")
        t=time.perf_counter()
        model=image_models[name](quality=quality,pretrained=True).to(device).eval()
        _MODEL_CACHE[key]=(model,time.perf_counter()-t)
    return _MODEL_CACHE[key]

def run_learned(name,quality,im,device,reps):
    model,load_s=get_model(name,quality,device)
    padded,size=pad64(im); x=tensor(padded,device)
    with torch.inference_mode():
        warm=model.compress(x); model.decompress(warm["strings"],warm["shape"])
    encode_times=[]; decode_times=[]; decoded=None; byte_count=0
    for _ in range(reps):
        with torch.inference_mode():
            t=time.perf_counter(); packed=model.compress(x); encode_times.append(time.perf_counter()-t)
            strings,shape=packed["strings"],packed["shape"]
            byte_count=sum(len(s) for group in strings for s in group)
            t=time.perf_counter(); decoded=model.decompress(strings,shape); decode_times.append(time.perf_counter()-t)
    arr=decoded["x_hat"].clamp(0,1).squeeze(0).permute(1,2,0).cpu().numpy()
    arr=np.rint(arr*255).clip(0,255).astype(np.uint8)
    rec=Image.fromarray(arr).crop((0,0,*size))
    return rec,byte_count,statistics.fmean(encode_times),statistics.fmean(decode_times),load_s

# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------
def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        if row.get("status")=="ok": groups[(row["codec"],row["protocol"],row["setting"])].append(row)
    out=[]
    for (codec,protocol,setting),items in sorted(groups.items()):
        d={"codec":codec,"protocol":protocol,"setting":setting,"successful_images":len(items)}
        for key in ("bpp","psnr_db","encode_time_s","decode_time_s"):
            d["mean_"+key]=statistics.fmean(float(x[key]) for x in items)
        for key in ("ms_ssim","lpips"):
            vals=[float(x[key]) for x in items if x.get(key) not in (None,"")]
            d["mean_"+key]=statistics.fmean(vals) if vals else None
        eps=[float(x["epsilon_pct"]) for x in items if x.get("epsilon_pct") not in (None,"")]
        if eps:
            d["mean_epsilon_pct"]=statistics.fmean(eps); d["max_epsilon_pct"]=max(eps)
            d["within_tolerance_images"]=sum(1 for x in items if str(x.get("within_tolerance")).lower()=="true")
            d["mean_rate_probes"]=statistics.fmean(float(x["probes"]) for x in items if x.get("probes") not in (None,""))
        out.append(d)
    return out

def rate_control_report(rows):
    groups=defaultdict(list)
    for row in rows:
        if row.get("status")=="ok" and row.get("protocol")=="rate_matched":
            groups[(row["codec"],row["target_bpp"])].append(row)
    out=[]
    for (codec,target),items in sorted(groups.items(),key=lambda kv:(kv[0][0],float(kv[0][1]))):
        eps=[float(x["epsilon_pct"]) for x in items]
        out.append({"codec":codec,"target_bpp":float(target),"images":len(items),
            "mean_bpp":statistics.fmean(float(x["bpp"]) for x in items),
            "mean_epsilon_pct":statistics.fmean(eps),"max_epsilon_pct":max(eps),
            "within_tolerance":sum(1 for x in items if str(x["within_tolerance"]).lower()=="true"),
            "mean_probes":statistics.fmean(int(x["probes"]) for x in items),
            "boundary_hits":sum(1 for x in items if x.get("search_bound") not in ("",None))})
    return out

def plot_rd(rows,outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grouped=defaultdict(list)
        for row in rows:
            if row.get("status")=="ok": grouped[row["codec"]].append((float(row["bpp"]),float(row["psnr_db"])))
        if not grouped: return None
        fig,ax=plt.subplots(figsize=(9,6))
        for codec,points in sorted(grouped.items()):
            points.sort()
            ax.plot([p[0] for p in points],[p[1] for p in points],marker="o",ms=3,label=codec)
        ax.set(xlabel="Measured bitrate (bits per pixel)",ylabel="PSNR (dB)",
            title="Rate-controlled rate-distortion comparison")
        ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(outdir/"rate_distortion_psnr.png",dpi=180); plt.close(fig)
        return "rate_distortion_psnr.png"
    except Exception as e: return f"not generated: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Resume support and row I/O
# ---------------------------------------------------------------------------
def load_rows(path):
    if not path.is_file(): return []
    with path.open(encoding="utf-8-sig",newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]

def write_rows(path,rows):
    ordered={}
    for row in rows:
        ordered[(row["image"],row["codec"],row["setting"])]=row
    keys=sorted(ordered)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction="ignore")
        writer.writeheader()
        for key in keys:
            row=ordered[key]
            writer.writerow({field:("" if row.get(field) is None else row.get(field,"")) for field in FIELDS})
    return len(keys)

def git_revision():
    try:
        import subprocess
        out=subprocess.run(["git","rev-parse","--short","HEAD"],capture_output=True,text=True,timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None

def main():
    p=argparse.ArgumentParser(description="E30 Milestone 3 rate-controlled benchmark")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset",type=Path); g.add_argument("--images",nargs="+",type=Path)
    p.add_argument("--output",type=Path,default=Path("results")/"m3")
    p.add_argument("--protocol",choices=("rate-matched","fixed-quality"),default="rate-matched",
        help="rate-matched steers classical codecs to --targets; fixed-quality reproduces the M2 grid")
    p.add_argument("--classical",nargs="+",choices=CLASSICAL,default=list(CLASSICAL))
    p.add_argument("--models",nargs="*",default=["bmshj2018-hyperprior","mbt2018-mean"],
        help="CompressAI image models; pass --models with no values to skip them")
    p.add_argument("--targets",nargs="+",type=float,default=[0.15,0.25,0.35,0.50,0.75],
        help="target bits per pixel (rate-matched protocol)")
    p.add_argument("--tolerance",type=float,default=0.01,
        help="relative rate tolerance, 0.01 = plus or minus one percent")
    p.add_argument("--max-probes",type=int,default=12,
        help="maximum rate-control encodes per image and target (8 for JPEG)")
    p.add_argument("--qualities",nargs="+",type=int,default=[1,2,3,4,5,6,7,8],
        help="quality grid for learned codecs, or for all codecs under fixed-quality")
    p.add_argument("--no-models",action="store_true",help="skip the learned codecs entirely")
    p.add_argument("--grid-codec",action="append",default=[],metavar="CODEC=v1,v2,...",
        help="per-codec fixed-quality grid, repeatable (e.g. JPEG=5,10,15,25,40,60); "
             "used by --protocol fixed-quality and by the rate-control ablation")
    p.add_argument("--repetitions",type=int,default=10)
    p.add_argument("--learned-repetitions",type=int,default=None,
        help="timing repetitions for the learned codecs (default: --repetitions). The learned "
             "rows are not the object of the timing study, so --learned-repetitions 1 keeps a "
             "long CPU run feasible; the value used is recorded in run_metadata.json")
    p.add_argument("--threads",type=int,default=1,
        help="torch/intra-op threads; 1 keeps CPU timings comparable between runs")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    p.add_argument("--resume",action="store_true",help="keep rows already in the output CSV and skip them")
    p.add_argument("--no-metrics",action="store_true",help="skip MS-SSIM/LPIPS (BPP and PSNR only)")
    p.add_argument("--no-plot",action="store_true")
    a=p.parse_args()
    if a.no_models: a.models=[]
    if a.repetitions<1: p.error("--repetitions must be >= 1")
    learned_repetitions=a.repetitions if a.learned_repetitions is None else a.learned_repetitions
    if learned_repetitions<1: p.error("--learned-repetitions must be >= 1")
    if a.max_probes<2: p.error("--max-probes must be >= 2")
    if not 0<a.tolerance<1: p.error("--tolerance must be in (0, 1)")
    if any(t<=0 for t in a.targets): p.error("--targets must be positive")
    if any(q<1 or q>100 for q in a.qualities): p.error("--qualities must be 1..100")
    if a.models and any(q>8 for q in a.qualities): p.error("CompressAI model qualities must be 1..8")
    if a.device=="cuda" and not torch.cuda.is_available(): p.error("CUDA is unavailable")
    device=torch.device("cuda" if a.device=="cuda" or (a.device=="auto" and torch.cuda.is_available()) else "cpu")
    if a.dataset:
        if not a.dataset.is_dir(): p.error(f"Dataset directory not found: {a.dataset}")
        paths=sorted(x for x in a.dataset.rglob("*") if x.is_file() and x.suffix.lower() in EXTS)
    else: paths=[x for x in a.images if x.is_file()]
    if not paths: p.error("No supported images found")
    if a.models:
        try:
            from compressai.zoo import image_models
        except Exception as e:
            raise RuntimeError(f"CompressAI is required but cannot be imported: {type(e).__name__}: {e}") from e
        unknown=[m for m in a.models if m not in image_models]
        if unknown: raise RuntimeError(f"Unknown CompressAI model(s): {unknown}")
        thirds=[q for q in a.qualities if q>8]
        if thirds: p.error(f"CompressAI qualities must be 1..8, got {thirds}")
    # Timings are only comparable if the thread count is fixed and recorded.
    torch.set_num_threads(max(1,a.threads))
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    csv_path=a.output/"benchmark_results.csv"
    rows=load_rows(csv_path) if a.resume else []
    done={(row["image"],row["codec"],row["setting"]) for row in rows}
    if a.resume and rows: print(f"Resuming: {len(rows)} rows already measured")
    availability={codec:probe_codec(codec) for codec in a.classical}
    # Optional per-codec fixed grids, e.g. --grid-codec JPEG=5,10,15,25,40,60.
    grid_spec={}
    for spec in a.grid_codec:
        name,sep,rest=spec.partition("=")
        key=name.strip().upper()
        key={"J2K":"JPEG2000"}.get(key,key)
        if not sep or not rest.strip(): p.error(f"--grid-codec expects CODEC=v1,v2,..., got {spec!r}")
        if key not in CLASSICAL: p.error(f"--grid-codec unknown codec {name.strip()!r}")
        try:
            parsed=[float(v) for v in rest.replace(";",",").split(",") if v.strip()]
        except ValueError:
            p.error(f"--grid-codec values must be numeric, got {rest!r}")
        if not parsed: p.error(f"--grid-codec {spec!r} has no values")
        grid_spec[key]=parsed
    for codec,(ok,note) in availability.items():
        if not ok: print(f"WARNING: {codec} unavailable ({note}); rows will be marked unavailable",file=sys.stderr)
    protocol="rate_matched" if a.protocol=="rate-matched" else "fixed_quality"
    targets=a.targets if a.protocol=="rate-matched" else []
    started=time.perf_counter()

    for index,path in enumerate(paths,1):
        im=read_image(path); w,h=im.size
        print(f"[{index}/{len(paths)}] {path.name} - {w}x{h}",flush=True)
        for codec in a.classical:
            ok,note=availability[codec]
            if not ok:
                key=(str(path),codec,"unavailable")
                if key not in done:
                    rows.append({"image":str(path),"codec":codec,"family":"classical","protocol":protocol,
                        "setting":"unavailable","status":"unavailable","notes":note})
                continue
            if targets:
                codec_values=[float(t) for t in targets]
            else:
                codec_values=[float(q) for q in grid_spec.get(codec,a.qualities)]
            if targets:
                points=[f"target={t:.4f}" for t in targets]
            else:
                points=[f"ratio={q:g}" if codec=="JPEG2000" else f"quality={q:g}" for q in codec_values]
            values=codec_values
            for setting,value in zip(points,values):
                key=(str(path),codec,setting)
                if key in done: continue
                try:
                    if targets:
                        match=match_rate(im,codec,value,a.tolerance,a.max_probes)
                        chosen=match["value"]
                        rec,payload,encode_s,decode_s=time_classical(im,codec,chosen,a.repetitions)
                        bpp=len(payload)*8/(w*h)
                        # Recompute the error from the timed payload so the stored
                        # rate and the stored error can never disagree.
                        epsilon=100.0*abs(bpp-value)/value
                        bounds=""
                        if match["bound"]: bounds=f"search boundary ({match['bound']}) reached"
                        notes=bounds
                        rows.append({"image":str(path),"codec":codec,"family":"classical","protocol":protocol,
                            "setting":setting,"target_bpp":value,"bpp":bpp,"epsilon_pct":epsilon,
                            "within_tolerance":str(epsilon<=100*a.tolerance*1.0000001).lower(),
                            "search_bound":match["bound"],"probes":match["probes"],
                            "codec_params":describe_params(codec,chosen),"payload_bytes":len(payload),
                            "width":w,"height":h,"psnr_db":psnr(im,rec),
                            "encode_time_s":encode_s,"decode_time_s":decode_s,"model_load_time_s":"",
                            "status":"ok","notes":notes,**({"ms_ssim":None,"lpips":None,"metric_notes":""} if a.no_metrics else metrics(im,rec))})
                    else:
                        rec,payload,encode_s,decode_s=time_classical(im,codec,value,a.repetitions)
                        rows.append({"image":str(path),"codec":codec,"family":"classical","protocol":protocol,
                            "setting":setting,"target_bpp":"","bpp":len(payload)*8/(w*h),"epsilon_pct":"",
                            "within_tolerance":"","search_bound":"","probes":"",
                            "codec_params":describe_params(codec,value),"payload_bytes":len(payload),
                            "width":w,"height":h,"psnr_db":psnr(im,rec),
                            "encode_time_s":encode_s,"decode_time_s":decode_s,"model_load_time_s":"",
                            "status":"ok","notes":"",**({"ms_ssim":None,"lpips":None,"metric_notes":""} if a.no_metrics else metrics(im,rec))})
                except Exception as e:
                    rows.append({"image":str(path),"codec":codec,"family":"classical","protocol":protocol,
                        "setting":setting,"status":"error","notes":f"{type(e).__name__}: {e}"})

        for name in a.models:
            for quality in a.qualities:
                setting=f"quality={quality}"
                key=(str(path),name,setting)
                if key in done: continue
                try:
                    rec,n,encode_s,decode_s,load_s=run_learned(name,quality,im,device,learned_repetitions)
                    rows.append({"image":str(path),"codec":name,"family":"learned","protocol":"learned_grid",
                        "setting":setting,"target_bpp":"","bpp":n*8/(w*h),"epsilon_pct":"",
                        "within_tolerance":"","search_bound":"","probes":"","codec_params":f"quality={quality}",
                        "payload_bytes":n,"width":w,"height":h,"psnr_db":psnr(im,rec),
                        "encode_time_s":encode_s,"decode_time_s":decode_s,"model_load_time_s":load_s,
                        "status":"ok","notes":"native quality lattice; not rate controlled",
                        **({"ms_ssim":None,"lpips":None,"metric_notes":""} if a.no_metrics else metrics(im,rec))})
                except Exception as e:
                    rows.append({"image":str(path),"codec":name,"family":"learned","protocol":"learned_grid",
                        "setting":setting,"status":"error","notes":f"{type(e).__name__}: {e}"})
        # Checkpoint after every image: a killed run keeps its finished work and
        # --resume can continue from the partial CSV instead of starting over.
        write_rows(csv_path,rows)

    written=write_rows(csv_path,rows)
    summary=aggregate(rows)
    if summary:
        with (a.output/"benchmark_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
            fields=sorted({k for row in summary for k in row})
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(summary)
        (a.output/"benchmark_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    rate_control=rate_control_report(rows)
    if rate_control:
        with (a.output/"rate_control.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=list(rate_control[0])); writer.writeheader(); writer.writerows(rate_control)
    plot=None if a.no_plot else plot_rd(rows,a.output)
    counts=Counter(row["status"] for row in rows)
    try:
        import compressai
        ca_version=getattr(compressai,"__version__","unknown")
    except Exception: ca_version=None
    try:
        import pytorch_msssim
        msssim_version=getattr(pytorch_msssim,"__version__","installed")
    except Exception: msssim_version=None
    try:
        import lpips
        lpips_version=getattr(lpips,"__version__","installed")
    except Exception: lpips_version=None
    tolerance_rows=[row for row in rows if row.get("status")=="ok" and row.get("protocol")=="rate_matched"]
    metadata={"milestone":"M3","protocol":a.protocol,"git_revision":git_revision(),
        "python":platform.python_version(),"platform":platform.platform(),
        "processor":platform.processor(),"cpu_count":__import__("os").cpu_count(),
        "threads":torch.get_num_threads(),"seed":a.seed,
        "pillow":PILLOW_VERSION,"numpy":np.__version__,"torch":torch.__version__,
        "compressai":ca_version,"pytorch_msssim":msssim_version,"lpips":lpips_version,
        "device":str(device),"cuda_available":torch.cuda.is_available(),
        "image_count":len(paths),"targets_bpp":a.targets,"tolerance":a.tolerance,
        "max_probes":a.max_probes,"qualities":a.qualities,"repetitions":a.repetitions,
        "learned_repetitions":learned_repetitions,
        "fixed_grid":grid_spec,
        "classical_codecs":a.classical,"learned_models":a.models,
        "rate_control":{"JPEG":"fractional quality 1-100 via libjpeg table scaling, 4:2:0 chroma",
            "JPEG2000":"target compression ratio, multiplicative refinement",
            "WEBP":"integer quality 0-100 lattice","AVIF":"integer quality 0-100 lattice",
            "learned":"fixed native quality lattice (no rate control without retraining)"},
        "timing":f"One excluded warm-up; classical times are means of {a.repetitions} repetitions, learned times means of {learned_repetitions}; model loading timed separately.",
        "learned_bpp":"Actual CompressAI entropy-coded strings; payload only, container overhead excluded.",
        "status_counts":dict(counts),"rows_written":written,"rate_distortion_plot":plot}
    if tolerance_rows:
        metadata["rate_tolerance"]={"rows":len(tolerance_rows),
            "within_tolerance":sum(1 for row in tolerance_rows if str(row["within_tolerance"]).lower()=="true"),
            "mean_epsilon_pct":statistics.fmean(float(row["epsilon_pct"]) for row in tolerance_rows),
            "max_epsilon_pct":max(float(row["epsilon_pct"]) for row in tolerance_rows)}
    metadata["elapsed_s"]=round(time.perf_counter()-started,2)
    (a.output/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Saved {written} rows to {csv_path.resolve()}")
    print(f"Status counts: {dict(counts)}")
    if metadata.get("rate_tolerance"):
        rt=metadata["rate_tolerance"]
        print(f"Rate tolerance: {rt['within_tolerance']}/{rt['rows']} rows within "
              f"{100*a.tolerance:.2f}% (mean |error| {rt['mean_epsilon_pct']:.2f}%)")
    if counts.get("error",0):
        print("Benchmark incomplete: inspect error notes in benchmark_results.csv.",file=sys.stderr)
        return 2
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except RuntimeError as exc:
        print(f"FATAL: {exc}",file=sys.stderr); raise SystemExit(2)

