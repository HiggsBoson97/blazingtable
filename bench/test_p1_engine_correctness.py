#!/usr/bin/env python3
import json, os, shutil, struct, subprocess, sys, tempfile, zlib
from pathlib import Path
from edit_contract import Contract

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / 'build'
CLI, GEN, BATCH, BRIDGE = B/'blazingtable', B/'gen_torture_dng', B/'blazingtable', B/'p1_bridge_probe'
fail=[]
def run(cmd, timeout=90):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=timeout)
def render_cli(args, timeout=90):
    return run([CLI, 'render', *args], timeout)
def batch_cli(args, timeout=180):
    return run([BATCH, 'batch', *args], timeout)
def check(name, ok, detail=''):
    print(('PASS' if ok else 'FAIL'), name, detail)
    if not ok: fail.append((name, detail))
def png_chunk(t,d): return struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d)&0xffffffff)
def write_png(path,w,h,pix):
    rows=[]
    for y in range(h): rows.append(b'\0'+b''.join(bytes(pix(x,y)) for x in range(w)))
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+png_chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+png_chunk(b'IDAT',zlib.compress(b''.join(rows)))+png_chunk(b'IEND',b''))
def read_png16(path):
    b=path.read_bytes(); pos=8; dat=b''
    while pos<len(b):
        n=struct.unpack('>I',b[pos:pos+4])[0]; typ=b[pos+4:pos+8]; d=b[pos+8:pos+8+n]; pos += 12+n
        if typ==b'IHDR': w,h,bd,ct,_,_,_=struct.unpack('>IIBBBBB',d)
        if typ==b'IDAT': dat += d
    raw=zlib.decompress(dat); ch=3; bpp=2 if bd==16 else 1; stride=w*ch*bpp
    rows=[]; prev=bytearray(stride); off=0
    for y in range(h):
        filt=raw[off]; off+=1; cur=bytearray(raw[off:off+stride]); off+=stride
        for i in range(stride):
            a=cur[i-ch*bpp] if i>=ch*bpp else 0; up=prev[i]; ul=prev[i-ch*bpp] if i>=ch*bpp else 0
            if filt==1: cur[i]=(cur[i]+a)&255
            elif filt==2: cur[i]=(cur[i]+up)&255
            elif filt==3: cur[i]=(cur[i]+((a+up)//2))&255
            elif filt==4:
                p=a+up-ul; pa,pb,pc=abs(p-a),abs(p-up),abs(p-ul)
                pr=a if pa<=pb and pa<=pc else (up if pb<=pc else ul)
                cur[i]=(cur[i]+pr)&255
        rows.append(bytes(cur)); prev=cur
    return w,h,bd,ch,bpp,rows

def pix(rows,ch,bpp,x,y):
    i=x*ch*bpp
    return tuple(rows[y][i+c*bpp] for c in range(ch))

def main():
    if not all(x.exists() for x in [CLI,GEN,BATCH,BRIDGE]):
        print('missing build products'); return 2
    with tempfile.TemporaryDirectory(prefix='bt_p1_reg_') as td:
        t=Path(td)
        r=run([GEN,t/'a.dng',640,480]); check('P1_setup_dng',r.returncode==0,r.stderr[-160:])
        def cli(inp,out,*args,timeout=90):
            return render_cli([inp,out,*args,'--overwrite','--log-json'],timeout)
        # 1. Warm-engine white balance + sharpen invalidation.
        (t/'s0.json').write_text(json.dumps({'ops':[{'op':'temperature','params':{'red':1.0,'green':1.0,'blue':1.0}},{'op':'sharpen','params':{'amount':0.1,'threshold':0}}]}))
        (t/'s1.json').write_text(json.dumps({'ops':[{'op':'temperature','params':{'red':1.8,'green':1.0,'blue':0.7}},{'op':'sharpen','params':{'amount':1,'threshold':0}}]}))
        sess='p1reg_'+str(os.getpid())
        try:
            a=cli(t/'a.dng',t/'warm0.jpg','--session',sess,'--edit-json',t/'s0.json','--width',160)
            b=cli(t/'a.dng',t/'warm1.jpg','--session',sess,'--edit-json',t/'s1.json','--width',160)
            c=cli(t/'a.dng',t/'cold1.jpg','--edit-json',t/'s1.json','--width',160)
            check('P1_1_spatial_wb_cache',a.returncode==b.returncode==c.returncode==0 and (t/'warm1.jpg').read_bytes()==(t/'cold1.jpg').read_bytes() and (t/'warm0.jpg').read_bytes()!=(t/'warm1.jpg').read_bytes())
        finally:
            render_cli(['--daemon-stop','--session',sess],timeout=20)
        # 2. Tone equalizer per-photo isolation in one warm session.
        write_png(t/'te1.png',64,64,lambda x,y:(30+x%20,30+x%20,30+x%20))
        write_png(t/'te2.png',64,64,lambda x,y:(120,20+(x*3)%100,30+(y*5)%120))
        (t/'te.json').write_text(json.dumps({'ops':[{'op':'toneequal','params':{'ev':[1]*9,'smoothing':1.2}}]}))
        sess+='te'
        try:
            cli(t/'te1.png',t/'te1out.png','--session',sess,'--edit-json',t/'te.json')
            cli(t/'te2.png',t/'te2warm.png','--session',sess,'--edit-json',t/'te.json')
            cc=cli(t/'te2.png',t/'te2cold.png','--edit-json',t/'te.json')
            check('P1_2_toneequal_photo_isolation',cc.returncode==0 and (t/'te2warm.png').read_bytes()==(t/'te2cold.png').read_bytes())
        finally:
            render_cli(['--daemon-stop','--session',sess],timeout=20)
        # 3. Explicit fusion flag is not a pixel-math mode.
        (t/'par.json').write_text(json.dumps({'ops':[{'op':'exposure','params':{'exposure':0.3}},{'op':'colorbalancergb','params':{'contrast':0.2,'vibrance':0.1}},{'op':'agx','params':{'curve_contrast_around_pivot':2.7}}]}))
        x=cli(t/'a.dng',t/'fused.jpg','--edit-json',t/'par.json','--width',160)
        y=cli(t/'a.dng',t/'unfused.jpg','--edit-json',t/'par.json','--width',160,'--no-fusion')
        check('P1_3_fused_unfused_parity',x.returncode==y.returncode==0 and (t/'fused.jpg').read_bytes()==(t/'unfused.jpg').read_bytes())
        # 4. Desktop bridge EDR display state cannot leak into full export.
        bp=run([BRIDGE,t/'a.dng',B/'spatial_kernels.metallib',t/'bridge'])
        check('P1_4_bridge_edr_export_tone_mapping',bp.returncode==0,bp.stderr[-160:])
        # 5. Generic edit-recipe contract: every op/key round-trips through XMP and canonical JSON.
        Contract(CLI, t/'contract', check).run_all()
        # 6. Drawn masks affect toneequal / channelmixerrgb / colorequal outside fused fast path.
        #    colorequal (E6 Oklab) is strictly achromatic-preserving on pure grey, so test its
        #    desaturation mask on a chromatic warm patch where sat=0 actually has chroma to remove.
        write_png(t/'gray.png',64,64,lambda x,y:(90,90,90))
        write_png(t/'warm.png',64,64,lambda x,y:(140,90,60))
        mask={'shapes':[{'type':'circle','cx':0.2,'cy':0.5,'radius':0.18,'feather':0.01}]}
        specs={
          'toneequal':('gray.png',(90,90,90),{'op':'toneequal','params':{'ev':[4]*9,'smoothing':1.0},'mask':mask}),
          'channelmixerrgb':('gray.png',(90,90,90),{'op':'channelmixerrgb','params':{'illuminant':7,'adaptation':1,'x':0.28,'y':0.30},'mask':mask}),
          'colorequal':('warm.png',(140,90,60),{'op':'colorequal','params':{'sat':[0.0]*8,'hue':[0.0]*8,'bright':[1.0]*8,'threshold':0.0},'mask':mask}),
        }
        mask_ok=True; details=[]
        for name,(src_name,expect_out,op) in specs.items():
            (t/(name+'.json')).write_text(json.dumps({'ops':[op]}))
            q=cli(t/src_name,t/(name+'_masked.png'),'--edit-json',t/(name+'.json'))
            if q.returncode: mask_ok=False; details.append(name+':rc'); continue
            w,h,bd,ch,bpp,rows=read_png16(t/(name+'_masked.png'))
            inside=pix(rows,ch,bpp,12,32); outside=pix(rows,ch,bpp,58,32)
            if inside==outside or outside!=expect_out[:ch]:
                mask_ok=False; details.append(name+f':in{inside}/out{outside}')
        check('P1_6_masks_te_chmix_colorequal',mask_ok,';'.join(details))
        # 7. Daemon per-request color/state hygiene.
        sess+='flags'
        try:
            cold=cli(t/'a.dng',t/'colddef.jpg','--width',160)
            p3=cli(t/'a.dng',t/'p3.jpg','--session',sess,'--width',160,'--p3')
            after=cli(t/'a.dng',t/'after.jpg','--session',sess,'--width',160)
            ok=cold.returncode==p3.returncode==after.returncode==0 and (t/'colddef.jpg').read_bytes()==(t/'after.jpg').read_bytes() and (t/'p3.jpg').read_bytes()!=(t/'after.jpg').read_bytes()
            check('P1_7_daemon_request_state_hygiene',ok)
        finally:
            render_cli(['--daemon-stop','--session',sess],timeout=20)
        # 8. Strict validation: unknown op, typoed parameter, recognized-but-unimplemented op.
        (t/'badop.json').write_text(json.dumps({'ops':[{'op':'exposur','params':{'exposure':1}}]}))
        (t/'badparam.json').write_text(json.dumps({'ops':[{'op':'exposure','params':{'exposur':1}}]}))
        (t/'unimpl.json').write_text(json.dumps({'ops':[{'op':'tonecurve','params':{}}]}))
        r1=cli(t/'a.dng',t/'bad1.jpg','--edit-json',t/'badop.json')
        r2=cli(t/'a.dng',t/'bad2.jpg','--edit-json',t/'badparam.json')
        r3=cli(t/'a.dng',t/'bad3.jpg','--edit-json',t/'unimpl.json')
        # A corrupt .btgrade sidecar must fail the batch instead of exporting junk.
        (t/'a.dng.btgrade').write_text('{"format":"blazingtable-grade","version":1,"ops":[{"op":"exposur"}]}')
        rb=batch_cli([t/'a.dng',t/'bout','--out-ext','jpg','--parallel','2'],timeout=30)
        (t/'a.dng.btgrade').unlink()
        rmiss=batch_cli([t/'does_not_exist.dng',t/'bout_miss','--out-ext','jpg'],timeout=30)
        check('P1_8_strict_validation_nonzero',r1.returncode!=0 and r2.returncode!=0 and r3.returncode!=0 and rb.returncode!=0 and rmiss.returncode!=0 and 'UNSUPPORTED_OP' in (r1.stdout+r1.stderr) and 'UNKNOWN_PARAM' in (r2.stdout+r2.stderr),f'rc={r1.returncode},{r2.returncode},{r3.returncode},batch={rb.returncode},missing={rmiss.returncode}')
        # 9. 60 MP batch memory safety at full output resolution.
        #    Uses an isolated (freshly created) output directory so no stale export can
        #    satisfy the dimension check, real native .btgrade sidecars so the batch
        #    autoload path is exercised, and asserts the reported job counters before
        #    inspecting any output pixel dimensions.
        g=run([GEN,t/'hi60.dng',8000,7500],timeout=120)
        # Two per-input native sidecars: the batch autoloads <input>.btgrade, so the
        # workload drives real tier-1 (denoise) and tier-3 (sharpen) graphs.
        wf1_ops={'ops':[{'op':'denoiseprofile','params':{'strength':0.5}},{'op':'exposure','params':{'exposure':0.4}}]}
        wf2_ops={'ops':[{'op':'sharpen','params':{'amount':1.4,'threshold':0.0}},{'op':'colorbalancergb','params':{'contrast':0.2,'vibrance':0.12}}]}
        for stem,ops in (('hi60_a',wf1_ops),('hi60_b',wf2_ops)):
            shutil.copy2(t/'hi60.dng',t/(stem+'.dng'))
            (t/(stem+'.json')).write_text(json.dumps(ops))
            wg=render_cli([t/(stem+'.dng'),t/(stem+'_w.png'),'--edit-json',t/(stem+'.json'),
                           '--overwrite','--write-grade',t/(stem+'.dng.btgrade'),'--width','64'],timeout=180)
            if wg.returncode!=0: print('sidecar write failed',wg.stderr[-200:])
        out60=t/'bout60'
        if out60.exists(): shutil.rmtree(out60)
        out60.mkdir()
        before=sorted(p.name for p in out60.iterdir())
        br=batch_cli([t/'hi60_a.dng',t/'hi60_b.dng',out60,'--out-ext','jpg','--parallel','2'],timeout=600)
        try:
            bj=json.loads(br.stdout)
        except ValueError:
            bj={}
        total=bj.get('photos_total',0); done=bj.get('photos_ok',0)
        expect=['hi60_a.jpg','hi60_b.jpg']
        after=sorted(p.name for p in out60.iterdir())
        jobs_ok=g.returncode==0 and total>0 and done==total and after==expect and before==[]
        dims=[]
        if jobs_ok:
            for name in expect:
                d=run(['sips','-g','pixelWidth','-g','pixelHeight',out60/name])
                dims.append('pixelWidth: 8000' in d.stdout and 'pixelHeight: 7500' in d.stdout)
        ok=br.returncode==0 and jobs_ok and dims==[True,True]
        detail=f'rc={br.returncode} photos_ok={done}/{total} files={after} dims={dims} '+(br.stderr or '')
        check('P1_9_60mp_batch_memory_safety',bool(ok),detail[-240:])
        xg=run([GEN,t/'xtrans.dng',780,540,'xtrans'],timeout=30)
        xr=cli(t/'xtrans.dng',t/'xtrans.jpg','--width',130,timeout=60)
        xj=json.loads(xr.stdout) if xr.returncode==0 and xr.stdout.strip().startswith('{') else {}
        check('P1_9b_xtrans_support_path',xg.returncode==0 and xr.returncode==0 and xj.get('geometry',{}).get('out_width')==130 and xj.get('audit',{}).get('nan_count')==0,(xr.stderr+xr.stdout)[-180:])
        # 10. Round 5 #1: Mask state survives canonical --dump-grade-json and recompiles pixel-identically.
        r5_mask={'opacity':0.75,'invert':False,'shapes':[{'type':'circle','cx':0.35,'cy':0.5,'radius':0.22,'feather':0.04}]}
        r5_mask_ok=True; r5_mask_det=[]
        for name,op in [
            ('toneequal',{'op':'toneequal','params':{'ev':[1.5]*9,'smoothing':1.2},'mask':r5_mask}),
            ('colorequal',{'op':'colorequal','params':{'sat':[0.2]*8,'hue':[0.0]*8,'bright':[0.5]*8,'threshold':0.0},'mask':r5_mask}),
            ('exposure',{'op':'exposure','params':{'exposure':1.2},'mask':r5_mask}),
        ]:
            xmp=t/f'r5m_{name}.btgrade'; j1=t/f'r5m_{name}_1.json'; j2=t/f'r5m_{name}_2.json'
            j1.write_text(json.dumps({'ops':[op]}))
            a=cli(t/'a.dng',t/f'r5m_{name}_1.png','--edit-json',j1,'--no-grade-autoload',
                  '--write-grade',xmp)
            d=render_cli(['--dump-grade-json',xmp])
            doc=json.loads(d.stdout) if d.returncode==0 else {}
            dumped=[o for o in doc.get('ops',[]) if o.get('op')==name]
            if a.returncode!=0 or d.returncode!=0 or not dumped or not dumped[0].get('mask',{}).get('enabled'):
                r5_mask_ok=False; r5_mask_det.append(f'{name}:dump'); continue
            j2.write_text(json.dumps({'ops':doc['ops']}))
            b=cli(t/'a.dng',t/f'r5m_{name}_2.png','--edit-json',j2,'--no-grade-autoload')
            if b.returncode!=0 or (t/f'r5m_{name}_1.png').read_bytes()!=(t/f'r5m_{name}_2.png').read_bytes():
                r5_mask_ok=False; r5_mask_det.append(f'{name}:pixels')
        check('P1_10_r5_mask_dump_roundtrip',r5_mask_ok,';'.join(r5_mask_det))
        # 11. Round 5 #2 & #8: Non-finite / float-overflowing numbers and invalid custom-op params are rejected.
        r5_val_ok=True; r5_val_det=[]
        for name,ops,code in [
            ('haze_1e100',[{'op':'hazeremoval','params':{'strength':1e100}}],'INVALID_PARAM_VALUE'),
            ('exp_1e100',[{'op':'exposure','params':{'exposure':1e100}}],'INVALID_PARAM_VALUE'),
            ('exp_str',[{'op':'exposure','params':{'exposure':'loud'}}],'INVALID_PARAM_VALUE'),
            ('flip_float',[{'op':'flip','params':{'orientation':1.5}}],'INVALID_PARAM_VALUE'),
            ('ce_short',[{'op':'colorequal','params':{'sat':[0.1,0.2]}}],'INVALID_PARAM_VALUE'),
            ('exp_alias',[{'op':'exposure','params':{'exposure':1.0,'ev':2.0}}],'ALIAS_CONFLICT'),
        ]:
            jf=t/f'r5v_{name}.json'; jf.write_text(json.dumps({'ops':ops}))
            rv=cli(t/'a.dng',t/f'r5v_{name}.png','--edit-json',jf,'--no-grade-autoload')
            if rv.returncode==0 or code not in (rv.stdout+rv.stderr):
                r5_val_ok=False; r5_val_det.append(f'{name}:rc={rv.returncode}')
        check('P1_11_r5_nonfinite_and_custom_validation',r5_val_ok,';'.join(r5_val_det))
        # 12. Round 5 #4: Parallel batch with XMP 90-degree flip exports full rotated geometry and exits non-zero on failure.
        fxmp=t/'r5_flip.btgrade'; fjson=t/'r5_flip.json'
        fjson.write_text(json.dumps({'ops':[{'op':'flip','params':{'orientation':5}}]}))
        fr=render_cli([t/'a.dng',t/'r5_flip_ref.jpg','--edit-json',fjson,'--no-grade-autoload',
                       '--write-grade',fxmp],timeout=60)
        fout=t/'bout_flip'; fout.mkdir()
        shutil.copy2(fxmp,t/'a.dng.btgrade')
        fb=batch_cli([t/'a.dng',fout,'--out-ext','jpg','--parallel','2'],timeout=120)
        (t/'a.dng.btgrade').unlink()
        fjpg=fout/'a.jpg'
        fdims=run(['sips','-g','pixelWidth','-g','pixelHeight',fjpg]) if fjpg.exists() else None
        fmiss=batch_cli([t/'does_not_exist.dng',t/'bout_miss','--out-ext','jpg','--parallel','2'],timeout=30)
        flip_ok=fr.returncode==0 and fb.returncode==0 and fjpg.exists() and fdims and 'pixelWidth: 480' in fdims.stdout and 'pixelHeight: 640' in fdims.stdout and fmiss.returncode!=0
        check('P1_12_r5_parallel_batch_xmp_flip',bool(flip_ok),f'fb={fb.returncode} miss={fmiss.returncode} '+(fdims.stdout if fdims else ''))
    print(f'P1_RESULT failures={len(fail)}')
    return 1 if fail else 0
if __name__=='__main__': sys.exit(main())
