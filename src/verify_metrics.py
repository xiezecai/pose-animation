"""Analytic metric checks with known errors, misses, and delay."""
import numpy as np
from evaluate import accuracy,lag_frames,scale_of
from motion import MP,GT
truth=np.arange(2*13*2,dtype=float).reshape(2,13,2)
pred=np.full((2,33,2),np.nan)
pred[0,MP]=truth[0,GT]+[3,4]
data={'gt':truth,'visible':np.ones((2,13),bool),'bbox':np.array([[0,0,60,80],[0,0,60,80]])}
m=accuracy(data,pred)
assert np.isclose(m['nme'],.05),m
assert m['coverage']==.5 and m['pck10']==.5,m
assert m['visible_count']==24 and m['detected_visible_count']==12,m
rng=np.random.default_rng(10)
x=np.cumsum(rng.normal(size=(150,1))*8,axis=0)
y=np.concatenate([np.full((3,1),np.nan),x[:-3]])
assert lag_frames(y,x)==3
assert np.allclose(scale_of({'bbox':np.array([[0,0,300,400]],dtype=np.uint16)}),[500.])
print('PASS: analytic 3-4-5 coordinate error, missed detection penalty, positive lag convention')
