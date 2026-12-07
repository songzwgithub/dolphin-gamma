import numpy as np
from dolphin.io._gamma_phase import HeightCorrectedPhaseReader, _weights
from dolphin.io._readers import PhaseCorrectedStackReader


def test_height_reader_full_edges_and_tiles():
    h,w=16,43; rx,ry=10,2; dx,dy=0.,1.
    yy,xx=np.mgrid[:h,:w]
    ly,lx=np.mgrid[:h//ry,:w//rx]
    p=(.1*(lx*rx+dx)+.2*(ly*ry+dy)).astype('f4')
    k=np.full_like(p,.07)
    delta=(np.sin(xx)*np.cos(yy)).astype('f4')
    r=HeightCorrectedPhaseReader(np.stack([p,p+2]),np.stack([k,k]),delta,(rx,ry),(dx,dy))
    expect=(.1*xx+.2*yy+.07*delta).astype('f4')
    got=r[...,slice(None),slice(None)]
    np.testing.assert_allclose(got[0],expect,rtol=0,atol=2e-6)
    np.testing.assert_allclose(got[1],expect+2,rtol=0,atol=2e-6)
    tiled=np.empty_like(got)
    for y in range(0,h,5):
        for x in range(0,w,7):
            a,b=slice(y,min(y+5,h)),slice(x,min(x+7,w))
            tiled[:,a,b]=r[...,a,b]
    np.testing.assert_array_equal(got,tiled)
    raw=np.ones((3,h,w),dtype='complex64')*(2+3j)
    raw[1,0,0]=0
    corrected=r.apply_to_block(raw,[0,1],[1,2],slice(None),slice(None),1)
    np.testing.assert_array_equal(corrected[0],raw[0])
    np.testing.assert_allclose(corrected[1:],raw[1:]*np.exp(1j*got),rtol=2e-6,atol=2e-6)
    np.testing.assert_array_equal(raw[0],np.full((h,w),2+3j,dtype='complex64'))
    np.testing.assert_allclose(PhaseCorrectedStackReader(raw,r,start_idx=1)[...,slice(None),slice(None)],corrected,rtol=0,atol=0)
