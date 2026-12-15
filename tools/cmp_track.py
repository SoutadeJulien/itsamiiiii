"""Suivi fin de l'alignement entre un signal source et sa copie enregistrée : sauts, corrélation."""
import sys, numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt, correlate
a,_=sf.read(sys.argv[1]); b,_=sf.read(sys.argv[2])
if b.ndim>1: b=b[:,0]
sos=butter(4,[200,6000],'bp',fs=48000,output='sos'); a=sosfiltfilt(sos,a); b=sosfiltfilt(sos,b)
seg=a[2*48000:6*48000]; c=correlate(b,seg,'valid',method='fft'); lag=int(np.argmax(c))-2*48000
W=960; rs=[]; jumps=0; L=[]
for t in range(0,len(a)-W,W):
    s=a[t:t+W]
    if np.sqrt(np.mean(s**2))<2e-3 or t+lag+W+200>len(b) or t+lag-200<0: continue
    best=(-2,lag)
    for d in range(lag-100,lag+101):
        x=b[t+d:t+d+W]; r=np.dot(s,x)/np.sqrt(np.dot(s,s)*np.dot(x,x)+1e-12)
        if r>best[0]: best=(r,d)
    if best[0]>0.8:
        if abs(best[1]-lag)>2: jumps+=1
        lag=best[1]
    rs.append(best[0])
rs=np.array(rs)
print(f'{sys.argv[2]}: corrélation médiane {np.median(rs):.4f}, fenêtres <0.99 : {np.mean(rs<0.99)*100:.0f} %, sauts {jumps}')
