"""Train the risk model on the full history CSV and save model.pkl.
Usage: python train.py [path_to_history_csv]"""
import sys,time,os
from engine import RiskModel,load_history,auc
if len(sys.argv)<2: sys.exit('Usage: python train.py path_to_history_csv')
path=sys.argv[1]
t=time.time(); D=load_history(path); M=RiskModel(); H=M.prepare_history(D); M.fit(H)
M.save(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model.pkl')); print(f'model.pkl saved: {len(H):,} CNs, weeks {H.wk.min()}-{H.wk.max()}, {time.time()-t:.0f}s')
