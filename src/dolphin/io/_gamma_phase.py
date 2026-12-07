"""Lazy GAMMA height-corrected phases on the full-resolution radar grid.

The shared DEM residual is calculated once. Native-endian low-resolution
phase/height sensitivity arrays are cached per ministack. No full-resolution
per-date phase files are created. Bilinear extrapolation at the outer edge
uses the nearest two samples, rather than clamping to a constant phase.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
from numba import njit, prange, get_num_threads


def _sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _map(path, shape, dtype):
    path = Path(path)
    if path.stat().st_size != int(np.prod(shape))*np.dtype(dtype).itemsize:
        raise ValueError(f'Invalid raster size: {path}')
    return np.memmap(path, mode='r', dtype=dtype, shape=shape)


def _weights(start, stop, n, look, origin):
    if n < 2 or look <= 0:
        raise ValueError('Invalid interpolation geometry')
    u = (np.arange(start, stop, dtype=np.float64)-origin)/look
    i = np.clip(np.floor(u).astype(np.int64), 0, n-2)
    return i, u-i


@njit(cache=True, nogil=True, inline='always')
def _bilinear(a, y, x, wy, wx):
    v00 = np.float64(a[y, x])
    v01 = np.float64(a[y, x+1])
    v10 = np.float64(a[y+1, x])
    v11 = np.float64(a[y+1, x+1])
    a0 = v00 + wx*(v01-v00)
    a1 = v10 + wx*(v11-v10)
    return a0 + wy*(a1-a0)


@njit(cache=True, nogil=True, parallel=True)
def _delta_kernel(full, low, iy, ix, wy, wx, out):
    for r in prange(full.shape[0]):
        for c in range(full.shape[1]):
            out[r,c] = full[r,c] - _bilinear(low,iy[r],ix[c],wy[r],wx[c])


@njit(cache=True, nogil=True, parallel=True)
def _phase_kernel(phase, kh, delta, bands, iy, ix, wy, wx, out):
    ny, nx = delta.shape
    for j in prange(len(bands)*ny):
        b, r = j//ny, j%ny
        p, k = phase[bands[b]], kh[bands[b]]
        for c in range(nx):
            v = _bilinear(p,iy[r],ix[c],wy[r],wx[c])
            v += _bilinear(k,iy[r],ix[c],wy[r],wx[c])*delta[r,c]
            out[b,r,c] = v


@njit(cache=True, nogil=True, parallel=True)
def _correct_kernel(phase, kh, delta, src_bands, dst_bands, iy, ix, wy, wx, sign, out):
    ny, nx = delta.shape
    for j in prange(len(src_bands)*ny):
        b, r = j//ny, j%ny
        p, k = phase[src_bands[b]], kh[src_bands[b]]
        dst = dst_bands[b]
        for c in range(nx):
            z = out[dst,r,c]
            if z == 0:
                continue
            v = _bilinear(p,iy[r],ix[c],wy[r],wx[c])
            v += _bilinear(k,iy[r],ix[c],wy[r],wx[c])*delta[r,c]
            # Match the historical Float32 phase convention before exp(i*phase).
            v = np.float32(sign*v)
            out[dst,r,c] = z*complex(np.cos(v),np.sin(v))


def prepare_dem_delta(full_dem, low_dem, output, full_shape, low_shape,
                      looks_xy, origin_xy, strip_rows=128):
    """Write a native-endian Float32 DEM residual, plus provenance, atomically."""
    full_dem, low_dem, output = map(Path,(full_dem,low_dem,output))
    full_shape, low_shape = tuple(full_shape), tuple(low_shape)
    rx, ry = looks_xy
    dx, dy = origin_xy
    if tuple(low_shape) != (full_shape[0]//ry,full_shape[1]//rx):
        raise ValueError('Low/full shape mismatch')
    output.parent.mkdir(parents=True,exist_ok=True)
    meta = output.with_name(output.name+'.json')
    source = {'schema':1,'full_shape':list(full_shape),'low_shape':list(low_shape),
              'looks_xy':list(looks_xy),'origin_xy':list(origin_xy),
              'full_dem_sha256':_sha(full_dem),'dem_sha256':_sha(low_dem),
              'dtype':'<f4','edge_mode':'linear_extrapolate'}
    if output.exists() or meta.exists():
        if output.exists() and meta.exists() and json.loads(meta.read_text()) == source:
            _map(output,full_shape,'<f4')
            print('[REUSE]', output, flush=True)
            return
        raise ValueError(f'Incompatible DEM residual cache: {output}')
    full = _map(full_dem,full_shape,'>f4')
    low = np.array(_map(low_dem,low_shape,'>f4'),dtype=np.float32,order='C')
    if not np.isfinite(low).all():
        raise ValueError('Nonfinite low DEM')
    partial = output.with_name(output.name+'.partial')
    if partial.exists():
        raise FileExistsError(partial)
    out = np.memmap(partial,mode='w+',shape=full_shape,dtype='<f4')
    ix,wx = _weights(0,full_shape[1],low_shape[1],rx,dx)
    for y in range(0,full_shape[0],strip_rows):
        stop = min(y+strip_rows,full_shape[0])
        iy,wy = _weights(y,stop,low_shape[0],ry,dy)
        block = np.array(full[y:stop],dtype=np.float32,order='C')
        if not np.isfinite(block).all():
            raise ValueError('Nonfinite full DEM')
        _delta_kernel(block,low,iy,ix,wy,wx,out[y:stop])
    out.flush()
    del out
    os.replace(partial,output)
    tmp = meta.with_name(meta.name+'.partial')
    tmp.write_text(json.dumps(source,indent=2))
    os.replace(tmp,meta)
    print('[PREPARED]',output,flush=True)


class HeightCorrectedPhaseReader:
    """Array-like reader for one real-SLC ministack; compressed SLCs excluded."""
    ndim = 3
    dtype = np.dtype('float32')

    def __init__(self,phase,kh,delta,looks_xy,origin_xy):
        self.phase = np.ascontiguousarray(phase,dtype=np.float32)
        self.kh = np.ascontiguousarray(kh,dtype=np.float32)
        self.delta = delta
        self.looks_xy = tuple(looks_xy)
        self.origin_xy = tuple(origin_xy)
        if self.phase.ndim != 3 or self.phase.shape != self.kh.shape or delta.ndim != 2:
            raise ValueError('Invalid phase, Kh or DEM residual dimensions')
        rx,ry = self.looks_xy
        if rx < 1 or ry < 1 or self.phase.shape[1:] != (delta.shape[0]//ry,delta.shape[1]//rx):
            raise ValueError('Invalid look geometry')
        self.shape = (self.phase.shape[0],*delta.shape)

    @classmethod
    def from_cache(cls,real_slc_files,cache_dir,delta_dem,reference_date,reference_par):
        cache_dir,delta_dem = Path(cache_dir),Path(delta_dem)
        dmeta = json.loads(delta_dem.with_name(delta_dem.name+'.json').read_text())
        if dmeta['dtype'] != '<f4' or dmeta['edge_mode'] != 'linear_extrapolate':
            raise ValueError('Unsupported DEM residual cache')
        full_shape, low_shape = tuple(dmeta['full_shape']),tuple(dmeta['low_shape'])
        refhash = _sha(reference_par)
        files = list(real_slc_files)
        if not files:
            raise ValueError('No real SLCs')
        phase = np.empty((len(files),*low_shape),dtype=np.float32)
        kh = np.empty_like(phase)
        dates = []
        for i,f in enumerate(files):
            f = Path(f)
            # GAMMA real inputs are DATE.rslc.vrt (or DATE.rslc).
            m = re.fullmatch(r'(\d{8})\.rslc(?:\.vrt)?',f.name)
            if not m:
                raise ValueError(f'Expected dated GAMMA real SLC, got {f}')
            date = m.group(1)
            dates.append(date)
            par = f.with_suffix('') if f.suffix == '.vrt' else f
            par = par.with_name(par.name+'.par')
            prefix = cache_dir/f'{reference_date}_{date}'
            meta = json.loads(Path(str(prefix)+'.json').read_text())
            expected = {'schema':1,'method':'multilook_height_corrected',
                        'reference_date':reference_date,'date':date,
                        'reference_sha256':refhash,'secondary_sha256':_sha(par),
                        'dtype':'>f4','phase_sign':1}
            expected.update({k:dmeta[k] for k in ('dem_sha256','full_shape','low_shape','looks_xy','origin_xy')})
            for k,v in expected.items():
                if meta.get(k) != v:
                    raise ValueError(f'Phase cache metadata mismatch {date}: {k}')
            phase[i] = _map(str(prefix)+'.phase',low_shape,'>f4')
            kh[i] = _map(str(prefix)+'.kh',low_shape,'>f4')
            if not np.isfinite(phase[i]).all() or not np.isfinite(kh[i]).all():
                raise ValueError(f'Nonfinite phase cache: {date}')
        if len(dates) != len(set(dates)):
            raise ValueError('Duplicate real SLC dates')
        delta = _map(delta_dem,full_shape,'<f4')
        return cls(phase,kh,delta,dmeta['looks_xy'],dmeta['origin_xy'])

    def __len__(self):
        return self.shape[0]

    def _geometry(self,rows,cols):
        y0,y1,ys = rows.indices(self.shape[1])
        x0,x1,xs = cols.indices(self.shape[2])
        if ys != 1 or xs != 1:
            raise ValueError('Only contiguous spatial slices supported')
        rx,ry = self.looks_xy
        dx,dy = self.origin_xy
        iy,wy = _weights(y0,y1,self.phase.shape[1],ry,dy)
        ix,wx = _weights(x0,x1,self.phase.shape[2],rx,dx)
        delta = np.ascontiguousarray(self.delta[y0:y1,x0:x1],dtype=np.float32)
        return delta,iy,ix,wy,wx

    def read_bands(self,bands,rows,cols):
        bands = np.ascontiguousarray(bands,dtype=np.int64)
        if np.any((bands<0)|(bands>=len(self))):
            raise IndexError('Invalid phase index')
        delta,iy,ix,wy,wx = self._geometry(rows,cols)
        out = np.empty((len(bands),*delta.shape),dtype=np.float32)
        _phase_kernel(self.phase,self.kh,delta,bands,iy,ix,wy,wx,out)
        return out

    def __getitem__(self,key):
        bands,rows,cols = key
        idx = np.arange(len(self))[slice(None) if bands is Ellipsis else bands]
        scalar = np.ndim(idx)==0
        a = self.read_bands(np.atleast_1d(idx),rows,cols)
        return a[0] if scalar else a

    def apply_to_block(self,slc_block,src_bands,dst_bands,rows,cols,sign):
        if sign not in (1,-1):
            raise ValueError('Invalid phase sign')
        src = np.ascontiguousarray(src_bands,dtype=np.int64)
        dst = np.ascontiguousarray(dst_bands,dtype=np.int64)
        out = np.array(slc_block,dtype=np.complex64,order='C',copy=True)
        if out.ndim!=3 or len(src)!=len(dst) or np.any((src<0)|(src>=len(self))) or np.any((dst<0)|(dst>=len(out))):
            raise ValueError('Invalid real/compressed band mapping')
        delta,iy,ix,wy,wx = self._geometry(rows,cols)
        if out.shape[1:]!=delta.shape:
            raise ValueError('SLC/DEM spatial block mismatch')
        _correct_kernel(self.phase,self.kh,delta,src,dst,iy,ix,wy,wx,sign,out)
        return out


def _main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('prepare')
    for name in ('full-dem','low-dem','output','metadata'):
        a.add_argument('--'+name,required=True,type=Path)
    b=sub.add_parser('validate')
    for name in ('cache-dir','delta-dem','reference-par','slc-dir','dates','exact-dir'):
        b.add_argument('--'+name,required=True,type=Path)
    b.add_argument('--reference-date',required=True)
    b.add_argument('--window',type=int,default=256)
    args=p.parse_args()
    if args.cmd=='prepare':
        m=json.loads(args.metadata.read_text())
        prepare_dem_delta(args.full_dem,args.low_dem,args.output,m['full_shape'],m['low_shape'],m['looks_xy'],m['origin_xy'])
        return
    dates=args.dates.read_text().split()
    files=[args.slc_dir/f'{d}.rslc.vrt' for d in dates]
    reader=HeightCorrectedPhaseReader.from_cache(files,args.cache_dir,args.delta_dem,args.reference_date,args.reference_par)
    h,w=reader.shape[1:]; n=min(args.window,h,w)
    # Stratified interior and all four edges/corners, including truncated range tail.
    ys=np.unique(np.linspace(0,h-n,9,dtype=int)); xs=np.unique(np.linspace(0,w-n,9,dtype=int))
    failed=False
    for i,d in enumerate(dates):
        exact=_map(args.exact_dir/f'{args.reference_date}_{d}.sim_orb',(h,w),'>f4')
        errors=[]; edge=[]; worst=0.
        for y in ys:
            for x in xs:
                rows,cols=slice(y,y+n),slice(x,x+n)
                pred=reader[i,rows,cols].astype(np.float64)
                diff=pred-exact[rows,cols].astype(np.float64)
                e=(diff+np.pi)%(2*np.pi)-np.pi
                if not np.isfinite(e).all(): raise ValueError(f'Nonfinite validation: {d}')
                e=np.abs(e); errors.append(e.ravel())
                if y in (0,h-n) or x in (0,w-n): edge.append(e.ravel())
                worst=max(worst,float(np.percentile(e,99)))
        a=np.concatenate(errors); ed=np.concatenate(edge)
        med,p95,p99=np.percentile(a,[50,95,99]); ep99=np.percentile(ed,99)
        ok=med<=.01 and p95<=.05 and p99<=.1 and ep99<=.1 and worst<=.1
        failed |= not ok
        print(f'{d} N={a.size} MED={med:.7f} RMSE={np.sqrt(np.mean(a*a)):.7f} P95={p95:.7f} P99={p99:.7f} EDGE_P99={ep99:.7f} WORST_WINDOW_P99={worst:.7f} {"PASS" if ok else "REVIEW"}',flush=True)
    if failed: raise SystemExit('Independent validation did not meet acceptance thresholds')
    print('INDEPENDENT VALIDATION PASS')


if __name__=='__main__':
    _main()
