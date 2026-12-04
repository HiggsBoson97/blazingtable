#!/usr/bin/env python3
import json, os, struct, subprocess, sys, tempfile, zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / 'build'
CLI, DAEMON, GEN, BATCH, BRIDGE = B/'blazingtable-cli', B/'blazingtabled', B/'gen_torture_dng', B/'blazingtable-batch', B/'p1_bridge_probe'
fail=[]
def run(cmd, timeout=90):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True, timeout=timeout)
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
    if not all(x.exists() for x in [CLI,DAEMON,GEN,BATCH,BRIDGE]):
        print('missing build products'); return 2
    with tempfile.TemporaryDirectory(prefix='bt_p1_reg_') as td:
        t=Path(td)
        r=run([GEN,t/'a.dng',640,480]); check('P1_setup_dng',r.returncode==0,r.stderr[-160:])
        def cli(inp,out,*args,timeout=90):
            return run([CLI,inp,out,*args,'--overwrite','--log-json'],timeout)
        # 1. Warm-engine white balance + sharpen invalidation.
        (t/'s0.json').write_text(json.dumps({'ops':[{'op':'temperature','params':{'red':1.0,'green':1.0,'blue':1.0}},{'op':'sharpen','params':{'radius':1,'amount':0.1,'threshold':0}}]}))
        (t/'s1.json').write_text(json.dumps({'ops':[{'op':'temperature','params':{'red':1.8,'green':1.0,'blue':0.7}},{'op':'sharpen','params':{'radius':2,'amount':1,'threshold':0}}]}))
        sess='p1reg_'+str(os.getpid())
        try:
            a=cli(t/'a.dng',t/'warm0.jpg','--session',sess,'--edit-json',t/'s0.json','--width',160)
            b=cli(t/'a.dng',t/'warm1.jpg','--session',sess,'--edit-json',t/'s1.json','--width',160)
            c=cli(t/'a.dng',t/'cold1.jpg','--edit-json',t/'s1.json','--width',160)
            check('P1_1_spatial_wb_cache',a.returncode==b.returncode==c.returncode==0 and (t/'warm1.jpg').read_bytes()==(t/'cold1.jpg').read_bytes() and (t/'warm0.jpg').read_bytes()!=(t/'warm1.jpg').read_bytes())
        finally:
            run([CLI,'--daemon-stop','--session',sess],timeout=20)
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
            run([CLI,'--daemon-stop','--session',sess],timeout=20)
        # 3. Explicit fusion flag is not a pixel-math mode.
        (t/'par.json').write_text(json.dumps({'ops':[{'op':'exposure','params':{'exposure':0.3}},{'op':'colorbalancergb','params':{'contrast':0.2,'vibrance':0.1}},{'op':'agx','params':{'curve_contrast_around_pivot':2.7}}]}))
        x=cli(t/'a.dng',t/'fused.jpg','--edit-json',t/'par.json','--width',160)
        y=cli(t/'a.dng',t/'unfused.jpg','--edit-json',t/'par.json','--width',160,'--no-fusion')
        check('P1_3_fused_unfused_parity',x.returncode==y.returncode==0 and (t/'fused.jpg').read_bytes()==(t/'unfused.jpg').read_bytes())
        # 4. Desktop bridge EDR display state cannot leak into full export.
        bp=run([BRIDGE,t/'a.dng',B/'spatial_kernels.metallib',t/'bridge'])
        check('P1_4_bridge_edr_export_tone_mapping',bp.returncode==0,bp.stderr[-160:])
        # 5. Representative complete XMP round trip including formerly dropped modern ops.
        ops=[
          {'op':'temperature','params':{'red':1.3,'green':1.0,'blue':0.8}}, {'op':'hotpixels','params':{'strength':0.4,'threshold':0.2}},
          {'op':'rawdenoise','params':{'threshold':0.02}}, {'op':'cacorrectrgb','params':{'radius':6,'strength':0.7}},
          {'op':'ashift','params':{'rotation':0.3,'lensshift_v':0.01,'lensshift_h':-0.02,'shear':0.01}},
          {'op':'lens','params':{'k1':0.01,'k2':-0.002,'tca_r':1.001,'tca_b':0.999,'vignette_corr':0.2}},
          {'op':'hazeremoval','params':{'strength':0.2,'distance':0.3}}, {'op':'denoiseprofile','params':{'strength':1.2}},
          {'op':'diffuse','params':{'iterations':5,'radius':3,'sharpness':0.2}}, {'op':'primaries','params':{'red_hue':0.02,'green_purity':0.03,'blue_hue':-0.01}},
          {'op':'rgblevels','params':{'black':0.01,'gray':0.5,'white':0.98}}, {'op':'colorharmonizer','params':{'anchor_hue':0.2,'pull_strength':0.3}},
          {'op':'contrastntexture','params':{'gain_coarse':1.1,'gain_medium':0.9,'gain_fine':1.2}}, {'op':'negadoctor','params':{'dmax':1.1,'black':-0.04,'gamma':3.8}},
          {'op':'spektrafilm','params':{'contrast':1.2,'saturation':1.1}}, {'op':'monochrome','params':{'a':0.1,'b':-0.1}},
          {'op':'colorcontrast','params':{'a_steepness':1.2,'b_steepness':0.8}}, {'op':'splittoning','params':{'shadow_hue':0.1,'shadow_saturation':0.2,'highlight_hue':0.6,'highlight_saturation':0.1}},
          {'op':'graduatednd','params':{'density':0.4,'rotation':0.2}}, {'op':'vignette','params':{'scale':0.9,'falloff_scale':1.2,'brightness':-0.2}},
          {'op':'filmicrgb','params':{'black_ev':-8.2,'white_ev':4.3,'contrast':1.4,'grey_source':0.22,'saturation':1.1}}, {'op':'blurs','params':{'type':1,'radius':3}}, {'op':'grain','params':{'scale':800,'strength':10}},
          {'op':'bilat','params':{'detail':0.4}}, {'op':'nlmeans','params':{'strength':30}}, {'op':'sharpen','params':{'radius':1.7,'amount':0.8,'threshold':0.02}},
          {'op':'highpass','params':{'contrast':20}}, {'op':'lowpass','params':{'radius':4,'contrast':1.1}}, {'op':'soften','params':{'amount':20}},
          {'op':'censorize','params':{'pixelate':8}}, {'op':'borders','params':{'size':0.02}}, {'op':'enlargecanvas','params':{'percent_left':1,'percent_right':2}},
          {'op':'ai_mask','params':{'mode':'point','feather':0.07,'invert':True,'points':[{'x':0.2,'y':0.3,'label':1}],'box':[0.1,0.2,0.8,0.9]}},
          {'op':'dither','params':{}}
        ]
        xmp=t/'roundtrip.xmp'
        (t/'xmp_spec.json').write_text(json.dumps({'write_xmp':str(xmp),'ops':ops}))
        rr=cli(t/'a.dng',t/'roundtrip.jpg','--edit-json',t/'xmp_spec.json','--width',96)
        val=run([CLI,'--validate',xmp])
        dump=run([CLI,'--dump-xmp-json',xmp])
        got=set()
        if dump.returncode==0:
            try: got={o['op'] for o in json.loads(dump.stdout).get('ops',[])}
            except Exception: pass
        want={o['op'] for o in ops}
        missing=want-got-{'temperature'}  # temperature is intentional core metadata, not a JSON dump edit op
        check('P1_5_xmp_roundtrip_modern_ops',rr.returncode==0 and val.returncode==0 and not missing,'missing='+repr(sorted(missing))+' val='+val.stderr[-100:])
        write_png(t/'xmp_pixels.png',64,48,lambda x,y:((x*17+y*3)%256,(x*5+y*13)%256,(x*11+y*7)%256))
        for op in [
            {'op':'filmicrgb','params':{'grey_source':0.22,'black_ev':-8.2,'white_ev':4.3,'contrast':1.4,'saturation':1.1}},
            {'op':'spektrafilm','params':{'contrast':1.2,'saturation':1.1}},
            {'op':'blurs','params':{'type':1,'radius':3,'angle':30}},
            {'op':'blurs','params':{'type':1,'radius':5,'angle':-45}},
        ]:
            name=op['op']+str(op['params'].get('angle',''))
            sidecar=t/(name+'.xmp'); spec=t/(name+'.json')
            direct=t/(name+'_direct.png'); restored=t/(name+'_restored.png')
            spec.write_text(json.dumps({'write_xmp':str(sidecar),'ops':[op]}))
            a=cli(t/'xmp_pixels.png',direct,'--edit-json',spec)
            b=run([CLI,t/'xmp_pixels.png',sidecar,restored,'--overwrite','--log-json'])
            d=run([CLI,'--dump-xmp-json',sidecar])
            params={}
            if d.returncode==0:
                params=next((o.get('params',{}) for o in json.loads(d.stdout).get('ops',[]) if o['op']==op['op']),{})
            lost={k:(v,params.get(k)) for k,v in op['params'].items() if k not in params or abs(params[k]-v)>1e-6}
            check('P1_5_xmp_params_'+name,a.returncode==b.returncode==d.returncode==0 and not lost,repr(lost))
            check('P1_5_xmp_pixels_'+name,a.returncode==b.returncode==0 and read_png16(direct)==read_png16(restored))
            if name=='filmicrgb':
                dumped=t/'filmic_dump.json'; dumped.write_text(d.stdout)
                c=cli(t/'xmp_pixels.png',t/'filmic_dump.png','--edit-json',dumped)
                check('P1_5_filmic_dump_recompile',a.returncode==d.returncode==c.returncode==0 and read_png16(direct)==read_png16(t/'filmic_dump.png'))
        baseline=t/'filmic_baseline.json'
        baseline.write_text(json.dumps({'ops':[{'op':'filmicrgb','params':{}}]}))
        base=cli(t/'xmp_pixels.png',t/'filmic_baseline.png','--edit-json',baseline)
        for key,value in {'grey_source':0.3,'black_ev':-5,'white_ev':2,'contrast':2,'saturation':0.3}.items():
            spec=t/('filmic_effect_'+key+'.json'); sidecar=t/('filmic_effect_'+key+'.xmp')
            spec.write_text(json.dumps({'write_xmp':str(sidecar),'ops':[{'op':'filmicrgb','params':{key:value}}]}))
            direct=t/('filmic_effect_'+key+'.png'); replay=t/('filmic_replay_'+key+'.png')
            a=cli(t/'xmp_pixels.png',direct,'--edit-json',spec)
            b=run([CLI,t/'xmp_pixels.png',sidecar,replay,'--overwrite','--log-json'])
            d=run([CLI,'--dump-xmp-json',sidecar])
            params=next((o['params'] for o in json.loads(d.stdout).get('ops',[]) if o['op']=='filmicrgb'),{}) if d.returncode==0 else {}
            check('P1_5_filmic_field_'+key,base.returncode==a.returncode==b.returncode==d.returncode==0 and abs(params.get(key,-999)-value)<1e-6 and read_png16(direct)==read_png16(replay) and read_png16(direct)!=read_png16(t/'filmic_baseline.png'))
        # 6. Drawn masks affect toneequal outside fused fast path.
        write_png(t/'gray.png',64,64,lambda x,y:(90,90,90))
        mask={'shapes':[{'type':'circle','cx':0.2,'cy':0.5,'radius':0.18,'feather':0.01}]}
        specs={
          'toneequal':{'op':'toneequal','params':{'ev':[4]*9,'smoothing':1.0},'mask':mask},
          'channelmixerrgb':{'op':'channelmixerrgb','params':{'illuminant':1,'adaptation':1,'x':0.28,'y':0.30,'temperature':3200,'gamut':1.0},'mask':mask},
          'colorequal':{'op':'colorequal','params':{'sat':[0.0]*8,'hue':[0.0]*8,'bright':[1.0]*8,'threshold':0.0},'mask':mask},
        }
        mask_ok=True; details=[]
        for name,op in specs.items():
            (t/(name+'.json')).write_text(json.dumps({'ops':[op]}))
            q=cli(t/'gray.png',t/(name+'_masked.png'),'--edit-json',t/(name+'.json'))
            if q.returncode: mask_ok=False; details.append(name+':rc'); continue
            w,h,bd,ch,bpp,rows=read_png16(t/(name+'_masked.png'))
            inside=pix(rows,ch,bpp,12,32); outside=pix(rows,ch,bpp,58,32)
            if inside==outside or outside!=(90,)*ch:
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
            run([CLI,'--daemon-stop','--session',sess],timeout=20)
        # 8. Strict validation: unknown op, typoed parameter, recognized-but-unimplemented op.
        (t/'badop.json').write_text(json.dumps({'ops':[{'op':'exposur','params':{'exposure':1}}]}))
        (t/'badparam.json').write_text(json.dumps({'ops':[{'op':'exposure','params':{'exposur':1}}]}))
        (t/'unimpl.json').write_text(json.dumps({'ops':[{'op':'tonecurve','params':{}}]}))
        r1=cli(t/'a.dng',t/'bad1.jpg','--edit-json',t/'badop.json')
        r2=cli(t/'a.dng',t/'bad2.jpg','--edit-json',t/'badparam.json')
        r3=cli(t/'a.dng',t/'bad3.jpg','--edit-json',t/'unimpl.json')
        (t/'invalid.xmp').write_text('<x:xmpmeta><broken')
        (t/'badmanifest.txt').write_text(f'0\t0\t{t}/a.dng\t{t}/invalid.xmp\n')
        rb=run([BATCH,t/'badmanifest.txt',t/'bout','jpg','--parallel','2'],timeout=30)
        check('P1_8_strict_validation_nonzero',r1.returncode!=0 and r2.returncode!=0 and r3.returncode!=0 and rb.returncode!=0 and 'UNSUPPORTED_OP' in (r1.stdout+r1.stderr) and 'UNKNOWN_PARAM' in (r2.stdout+r2.stderr),f'rc={r1.returncode},{r2.returncode},{r3.returncode},batch={rb.returncode}')
        for key in ['latitude','radius','grey_sorce','sat_red']:
            spec=t/('bad_filmic_'+key+'.json')
            spec.write_text(json.dumps({'ops':[{'op':'filmicrgb','params':{key:0.8}}]}))
            r=cli(t/'a.dng',t/('bad_filmic_'+key+'.png'),'--edit-json',spec,'--width',64)
            check('P1_8_filmic_reject_'+key,r.returncode!=0 and 'UNKNOWN_PARAM' in r.stdout+r.stderr,f'rc={r.returncode}')
        # 9. 60 MP batch memory safety at full output resolution.
        g=run([GEN,t/'hi60.dng',8000,7500],timeout=120)
        (t/'manifest.txt').write_text(f'0\t0\t{t}/hi60.dng\t-\n')
        (t/'bout').mkdir()
        br=run([BATCH,t/'manifest.txt',t/'bout','jpg','--parallel','2'],timeout=180)
        out=t/'bout'/'photo_000_wf1.jpg'
        dims=run(['sips','-g','pixelWidth','-g','pixelHeight',out]) if out.exists() else None
        ok=br.returncode==0 and out.exists() and dims and 'pixelWidth: 8000' in dims.stdout and 'pixelHeight: 7500' in dims.stdout and '"photos_ok": 1' in br.stdout
        check('P1_9_60mp_batch_memory_safety',bool(ok),(br.stderr+br.stdout)[-240:])
        xg=run([GEN,t/'xtrans.dng',780,540,'xtrans'],timeout=30)
        xr=cli(t/'xtrans.dng',t/'xtrans.jpg','--width',130,timeout=60)
        xj=json.loads(xr.stdout) if xr.returncode==0 and xr.stdout.strip().startswith('{') else {}
        check('P1_9b_xtrans_support_path',xg.returncode==0 and xr.returncode==0 and xj.get('geometry',{}).get('out_width')==130 and xj.get('audit',{}).get('nan_count')==0,(xr.stderr+xr.stdout)[-180:])
    print(f'P1_RESULT failures={len(fail)}')
    return 1 if fail else 0
if __name__=='__main__': sys.exit(main())
