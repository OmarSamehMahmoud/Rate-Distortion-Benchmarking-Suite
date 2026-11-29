"""E30 Milestone 2 benchmark runner.
Supports JPEG/JPEG2000/WebP/AVIF where Pillow has codec support and pretrained
CompressAI models via actual compress()/decompress() bitstreams.
"""
import argparse,csv,io,json,math,platform,time,statistics
from pathlib import Path
import numpy as np
import torch
from PIL import Image,features

EXTS={".png",".jpg",".jpeg",".bmp",".tif",".tiff",".webp"}
def load(p):
    with Image.open(p) as im:return im.convert("RGB")
def tensor(im,device):
    a=np.asarray(im,dtype=np.float32)/255
    return torch.from_numpy(a).permute(2,0,1).unsqueeze(0).to(device)
def pad64(im):
    w,h=im.size; W=((w+63)//64)*64; H=((h+63)//64)*64
    a=np.asarray(im)
    if (w,h)!=(W,H):a=np.pad(a,((0,H-h),(0,W-w),(0,0)),mode="edge")
    return Image.fromarray(a.astype(np.uint8)),(w,h)
def psnr(a,b):
    x,y=np.asarray(a,np.float32),np.asarray(b,np.float32); mse=float(np.mean((x-y)**2))
    return float("inf") if mse==0 else 20*math.log10(255/math.sqrt(mse))
def metrics(a,b):
    out={"ms_ssim":None,"lpips":None,"metric_notes":""}; notes=[]
    try:
        from pytorch_msssim import ms_ssim
        if min(a.size)>=160:out["ms_ssim"]=float(ms_ssim(tensor(a,torch.device("cpu")),tensor(b,torch.device("cpu")),data_range=1.).item())
        else:notes.append("MS-SSIM skipped: small image")
    except Exception as e:notes.append(f"MS-SSIM unavailable: {e}")
    try:
        import lpips
        m=lpips.LPIPS(net="alex").eval()
        with torch.no_grad():out["lpips"]=float(m(tensor(a,torch.device("cpu"))*2-1,tensor(b,torch.device("cpu"))*2-1).item())
    except Exception as e:notes.append(f"LPIPS unavailable: {e}")
    out["metric_notes"]="; ".join(notes);return out
def supported(c):
    try:
        return (bool(features.check_codec("jpg_2000")) if c=="JPEG2000" else
                bool(features.check("webp")) if c=="WEBP" else
                bool(features.check("avif")) if c=="AVIF" else True)
    except Exception:return False
def classical(im,c,q):
    opts={"JPEG":{"quality":q,"optimize":True},
          "JPEG2000":{"quality_mode":"rates","quality_layers":[max(1.,100./q)]},
          "WEBP":{"quality":q},"AVIF":{"quality":q}}[c]
    buf=io.BytesIO(); t=time.perf_counter(); im.save(buf,format=c,**opts); et=time.perf_counter()-t
    data=buf.getvalue(); t=time.perf_counter(); buf.seek(0)
    with Image.open(buf) as x:x.load(); rec=x.convert("RGB")
    return rec,len(data),et,time.perf_counter()-t
def learned(name,q,im,device,nrep):
    from compressai.zoo import image_models
    model=image_models[name](quality=q,pretrained=True).to(device).eval()
    padded,size=pad64(im); x=tensor(padded,device)
    with torch.inference_mode():model.compress(x) # warm-up excluded
    es=[]; ds=[]
    for _ in range(nrep):
        with torch.inference_mode():
            t=time.perf_counter(); packed=model.compress(x); es.append(time.perf_counter()-t)
            strings,shape=packed["strings"],packed["shape"]
            nbytes=sum(len(s) for group in strings for s in group)
            t=time.perf_counter(); dec=model.decompress(strings,shape); ds.append(time.perf_counter()-t)
    arr=(dec["x_hat"].clamp(0,1).squeeze(0).permute(1,2,0).cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
    rec=Image.fromarray(arr).crop((0,0,*size))
    return rec,nbytes,statistics.mean(es),statistics.mean(ds)
def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--dataset",type=Path);g.add_argument("--images",nargs="+",type=Path)
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--classical",nargs="+",default=["JPEG","JPEG2000","WEBP","AVIF"])
    p.add_argument("--models",nargs="*",default=["bmshj2018-hyperprior","mbt2018-mean"])
    p.add_argument("--qualities",nargs="+",type=int,default=[1,2,3,4,5,6])
    p.add_argument("--repetitions",type=int,default=10);p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    a=p.parse_args(); device=torch.device("cuda" if (a.device=="cuda" or (a.device=="auto" and torch.cuda.is_available())) else "cpu")
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    paths=sorted(x for x in a.dataset.rglob("*") if x.is_file() and x.suffix.lower() in EXTS) if a.dataset else a.images
    if not paths:raise RuntimeError("No supported images")
    rows=[]
    for path in paths:
        im=load(path); w,h=im.size
        for c in a.classical:
            if not supported(c):
                rows.append(dict(image=str(path),codec=c,status="unavailable",notes="Pillow codec support unavailable"));continue
            for q in a.qualities:
                try:
                    rec,n,et,dt=classical(im,c,q);rows.append(dict(image=str(path),codec=c,setting=f"quality={q}",status="ok",width=w,height=h,bpp=n*8/(w*h),psnr_db=psnr(im,rec),encode_time_s=et,decode_time_s=dt,**metrics(im,rec)))
                except Exception as e:rows.append(dict(image=str(path),codec=c,setting=f"quality={q}",status="error",notes=f"{type(e).__name__}: {e}"))
        for name in a.models:
            for q in a.qualities:
                try:
                    rec,n,et,dt=learned(name,q,im,device,a.repetitions);m=metrics(im,rec)
                    rows.append(dict(image=str(path),codec=name,setting=f"quality={q}",status="ok",width=w,height=h,bpp=n*8/(w*h),psnr_db=psnr(im,rec),encode_time_s=et,decode_time_s=dt,**m))
                except Exception as e:rows.append(dict(image=str(path),codec=name,setting=f"quality={q}",status="error",notes=f"{type(e).__name__}: {e}"))
    a.output.mkdir(parents=True,exist_ok=True); fields=sorted({k for r in rows for k in r})
    with (a.output/"benchmark_results.csv").open("w",newline="",encoding="utf-8") as f:
        wri=csv.DictWriter(f,fieldnames=fields);wri.writeheader();wri.writerows(rows)
    meta={"python":platform.python_version(),"platform":platform.platform(),"torch":torch.__version__,"device":str(device),"image_count":len(paths),"qualities":a.qualities,"classical":a.classical,"models":a.models,"repetitions":a.repetitions,"timing":"learned warm-up excluded; learned repetitions averaged; classical single-pass"}
    (a.output/"run_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"Saved {len(rows)} rows to {a.output.resolve()}")
if __name__=="__main__":main()
