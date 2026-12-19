"""Further tests after rewrite.py. Compare central rays at half the mesh
and check two directions near the sufficient sector edges and one bisector.
"""
from rewrite import csv,DATA,AMPLITUDES,register,simulate,signed_trials,np

def main():
    with (DATA/'rewrite.csv').open() as f:
        references = list(csv.DictReader(f))
    n = 0
    worst = 0.
    for k in range(2,7):
        for amp in (1.,*AMPLITUDES):
            ref = [r for r in references if int(r['k'])==k and float(r['p'])==amp]
            for x,y in zip(ref,signed_trials(k,amp,h=.0125),strict=True):
                for field in ('start','index','sign','target','flow_load','flow_release'):
                    assert int(x[field])==y[field]
                if x['flow_time']:
                    worst = max(worst,abs(float(x['flow_time'])-y['flow_time']))
            model,states,a,w,d,T = register(k,amp)
            limit = np.rad2deg(2*np.arcsin(a/16))
            n_on = n_off = n_mid = 0
            for b,rest in enumerate(states):
                for i in range(k):
                    for sign in (1,-1):
                        goal = b | (1<<i) if sign>0 else b & ~(1<<i)
                        angle = 180*i/k+(180 if sign<0 else 0)
                        for offset in (-.99999*limit,.99999*limit):
                            result = simulate(model,rest,states[goal],angle+offset,amp,T,i)
                            if goal!=b:
                                n_on += 1
                            else:
                                n_off += 1
                        # Halfway to the next signed ray. No write is predicted.
                        simulate(model,rest,rest,angle+90/k,amp,T,i)
                        n_mid += 1
            n += n_on+n_off+n_mid
            print('k,p',k,amp,'sector changes, sector nulls, bisector nulls',
                  n_on,n_off,n_mid,flush=True)
    print('Refined cases',len(references),'max time shift',worst,'additional directions',n)

if __name__=='__main__':
    main()
