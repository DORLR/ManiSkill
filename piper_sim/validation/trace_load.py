# BRAID trace.jsonl loader, copied unchanged from the laptop analysis (inputs/my_analysis_scripts/rev_data/ld.py).
import json, datetime as dt, numpy as np
def T(s): return dt.datetime.fromisoformat(s).timestamp()
J=['joint%d'%i for i in range(1,7)]
def load(path):
    cmd=[];cmdtw=[];jc=[];js=[];pp=[];cs=[];req={};moves=[];tr=[]
    for line in open(path):
        d=json.loads(line); ty=d.get('type'); top=d.get('topic')
        if ty=='signal':
            a=d['data']; ts=T(d['ts'])
            if top=='cartesian_command':
                if a['position_m'] is not None: cmd.append((ts,a['stamped_at_s'],*a['position_m']))
                else: cmdtw.append((ts,a['stamped_at_s']))
            elif top=='joint_command': jc.append((ts,a['stamped_at_s'],*[a['positions'][j] for j in J]))
            elif top=='joint_state' and a.get('source_agent')=='arm' and 'joint1' in a['positions']:
                tg=a.get('targets') or {}
                js.append((ts,T(a['timestamp']),*[a['positions'][j] for j in J],*[tg.get(j,np.nan) for j in J]))
            elif top=='point_pose' and a.get('at')=='tool': pp.append((ts,T(a['timestamp']),*a['translation']))
            elif top=='contact_state': cs.append((ts,a['f_axial'],a['f_lateral']))
        elif ty=='trace':
            a=d['data']
            if a.get('requested_interface') in('move_compliant','follow_trajectory'):
                if d['category']=='Request': req[a['request_id']]=(T(d['ts']),a['requested_interface'],a.get('parameters'))
                elif 'result' in a:
                    t0,ri,p=req[a['request_id']]; moves.append(dict(t0=t0,t1=T(d['ts']),ri=ri,p=p,res=a['result'].get('returned_values')))
    A=lambda x: np.array(x,float)
    return dict(cmd=A(cmd),tw=A(cmdtw),jc=A(jc),js=A(js),pp=A(pp),cs=A(cs)),moves
