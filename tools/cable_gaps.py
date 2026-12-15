"""Trous de silence insérés dans un enregistrement du câble, et ressemblance avec la sortie interne."""
import sys, numpy as np, soundfile as sf
from scipy.signal import correlate
s,_=sf.read(sys.argv[1]); c,_=sf.read(sys.argv[2])
z=(np.abs(c)<1e-7).astype(int); d=np.diff(np.r_[0,z,0]); st=np.where(d==1)[0]; en=np.where(d==-1)[0]
runs=[(round(a/48000,2),b-a) for a,b in zip(st,en) if a>240 and b-a>=4 and np.abs(c[a-240:a]).max()>0.01 and b+240<len(c) and np.abs(c[b:b+240]).max()>0.01]
print('trous de silence au milieu du son :', len(runs), runs[:12])
seg=s[10*48000:14*48000]; cc=correlate(c,seg,'valid',method='fft'); d0=int(np.argmax(np.abs(cc)))-10*48000
r=[]
for t in range(6,36):
    a=s[t*48000:t*48000+4800]
    if np.abs(a).max()<0.01: continue
    r.append(max(np.dot(a,c[t*48000+d:t*48000+d+4800])/np.sqrt(np.dot(a,a)*np.dot(c[t*48000+d:t*48000+d+4800],c[t*48000+d:t*48000+d+4800])+1e-12) for d in range(d0-300,d0+300)))
print('ressemblance par fenêtre de 100 ms : médiane %.3f, min %.3f' % (np.median(r), np.min(r)))
