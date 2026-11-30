import pickle,numpy as np,pandas as pd
from scipy import stats
P=pd.read_csv('../results/predictions.csv');y=P['y_true'].values
rows=[]
for tag in ['r010_arima_G0','r010_ax_G2_ind','r010_ax_G3_all']:
    st=pickle.load(open(f'../checkpoints/wf_{tag}.pkl','rb'));p=st['preds']
    n=len(y);Py=y.mean();Px=p.mean();Pa=(p==y).mean();Ps=Py*Px+(1-Py)*(1-Px)
    vP=Ps*(1-Ps)/n;vPs=((2*Py-1)**2*Px*(1-Px))/n+((2*Px-1)**2*Py*(1-Py))/n+4*Py*Px*(1-Py)*(1-Px)/n**2
    pt=(Pa-Ps)/np.sqrt(vP-vPs) if (vP-vPs>0 and 0<Px<1) else np.nan
    rows.append({'model':tag,'DA':Pa,'pred_up':Px,'PT':pt,'p_one':stats.norm.sf(pt) if pt==pt else np.nan,'converged':st['converged']})
df=pd.DataFrame(rows);df.to_csv('../results/extra_arima010_wf.csv',index=False);print(df.round(4))
