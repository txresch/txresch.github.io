import numpy as np, wave, sys
SR=44100; BPM=100; beat=60/BPM; bar=4*beat
rng=np.random.default_rng(7)
def note(m): return 440*2**((m-69)/12)
def env(n,a=0.01,r=0.3):
    t=np.arange(n)/SR; e=np.minimum(1,t/a)*np.exp(-t/r); return e
# progression (Am F C G variants), 8 bars per section
progA=[[57,60,64],[53,57,60],[48,52,55],[55,59,62]]
progB=[[53,57,60],[55,59,62],[57,60,64],[52,56,59]]
sections=[('intro',progA,8),('a',progA,16),('b',progB,8),('a',progA,16),('b',progB,8),('a',progA,16),('outro',progA,8)]
total_bars=sum(s[2] for s in sections)
N=int(total_bars*bar*SR)+SR*2
L=np.zeros(N); R=np.zeros(N)
def add(sig,start,pan=0.5,g=1.0):
    i=int(start*SR); j=min(N,i+len(sig)); s=sig[:j-i]*g
    L[i:j]+=s*(1-pan)*2**0.5*0.7; R[i:j]+=s*pan*2**0.5*0.7
def saw_soft(f,n,det=0.0):
    t=np.arange(n)/SR; out=0
    for k in range(1,9): out=out+np.sin(2*np.pi*f*k*t*(1+det))/k*(0.85**k)
    return out
def kick(n=int(0.35*SR)):
    t=np.arange(n)/SR; f=50+90*np.exp(-t*30); ph=2*np.pi*np.cumsum(f)/SR
    return np.sin(ph)*np.exp(-t*9)
def snare(n=int(0.25*SR)):
    t=np.arange(n)/SR; nz=rng.standard_normal(n)
    nz=np.convolve(nz,[1,-0.6],'same')
    return (nz*0.5+np.sin(2*np.pi*190*t)*0.5)*np.exp(-t*18)
def hat(n=int(0.06*SR)):
    t=np.arange(n)/SR; nz=rng.standard_normal(n); nz=np.diff(np.r_[0,nz]); return nz*np.exp(-t*60)
K,S,H=kick(),snare(),hat()
t0=0.0; barno=0
for name,prog,nb in sections:
    for b in range(nb):
        ch=prog[b%4]; st=t0+b*bar
        intensity={'intro':0.5,'a':1.0,'b':0.85,'outro':0.5}[name]
        fade=1.0
        if name=='outro': fade=1-b/nb
        if name=='intro': fade=0.3+0.7*b/nb
        # pad
        n=int(bar*SR)
        for m in ch:
            p=(saw_soft(note(m),n,0.002)+saw_soft(note(m),n,-0.002))*0.5
            e=np.minimum(1,np.arange(n)/(0.4*SR))*np.minimum(1,(n-np.arange(n))/(0.3*SR))
            add(p*e,st,0.5,0.05*fade)
        # bass
        bn=ch[0]-12
        for q in range(8):
            if q in (0,3,4,6):
                n2=int(beat*0.9*SR); tt=np.arange(n2)/SR
                s=np.sin(2*np.pi*note(bn)*tt)+0.3*np.sin(4*np.pi*note(bn)*tt)
                add(s*env(n2,0.005,0.35),st+q*beat/2,0.5,0.22*fade)
        # arp / pluck
        if name in('a','b'):
            seq=[ch[0]+12,ch[1]+12,ch[2]+12,ch[1]+12]
            for q in range(8):
                m=seq[q%4]+(12 if (q==6 and b%2) else 0)
                n2=int(0.4*SR); tt=np.arange(n2)/SR
                s=np.sin(2*np.pi*note(m)*tt)+0.25*np.sin(6*np.pi*note(m)*tt)
                add(s*env(n2,0.003,0.12),st+q*beat/2,0.3+0.4*(q%2),0.06*intensity)
        # drums
        if name!='intro' or b>=4:
            for q in range(4):
                add(K,st+q*beat,0.5,0.55*fade*(1 if name!='intro' else 0.7))
                if q in(1,3) and name!='intro': add(S,st+q*beat,0.5,0.18*fade)
            for q in range(8):
                add(H,st+q*beat/2+(0.012 if q%2 else 0),0.65,0.08*fade)
    t0+=nb*bar
# simple reverb-ish: feedback delays
def verb(x):
    y=x.copy()
    for d,g in ((0.031,0.3),(0.047,0.25),(0.071,0.2),(0.113,0.15)):
        k=int(d*SR); y[k:]+=x[:-k]*g
    return y
L=verb(L); R=verb(R)
L=L[:int(t0*SR)+SR]; R=R[:int(t0*SR)+SR]
m=max(np.abs(L).max(),np.abs(R).max()); L/=m/0.89; R/=m/0.89
L=np.tanh(L*1.2)/np.tanh(1.2); R=np.tanh(R*1.2)/np.tanh(1.2)
d=(np.stack([L,R],1)*32767).astype('<i2')
with wave.open(sys.argv[1],'wb') as w: w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes(d.tobytes())
print(t0)
