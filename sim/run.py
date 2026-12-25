from pathlib import Path
from datetime import datetime, timezone
import os,sys,json,subprocess,tempfile,math,itertools
os.environ.setdefault('MUJOCO_GL','glfw');sim=Path(__file__).resolve().parent;sys.path.insert(0,str(sim/'runtime'));import numpy as np,cv2,mujoco
from goal_slots import FIELD_CENTERS as CENTERS, plan, delivery_path
from physics import Physics
from room_appearance import PRESETS
from referee import Referee, sample_solo_layout
from field_spec import GOALS, GOAL_A_Y0, GOAL_A_Y1, GOAL_A_X1, center
from camera import Camera, prepare,postprocess
from core import wrap,WHEEL
from piece_spec import HALF_HEIGHT_M, RADIUS_M, SPAWN_Z_M
from video_settings import RECORDING_TIMEZONE, VIDEO_FPS, recording_label
def make_board(seed):
 return dict(seed=seed,start=list(center("start_A")),points=sample_solo_layout(seed)[:,:2].tolist())
board=make_board(int(os.environ.get('BOARD_SEED','77')))
appearance=os.environ.get('SIM_APPEARANCE','baseline')
if appearance not in PRESETS:raise SystemExit(f"SIM_APPEARANCE must be one of: {', '.join(PRESETS)}")
run_name=f"sim-match-field-random-seed-{board['seed']}"+('' if appearance=='baseline' else f'-{appearance}')
score_model=os.environ.get('SIM_SCORE_MODEL')
if score_model:
 run_name+=datetime.now(timezone.utc).strftime('-score-shadow-%Y%m%dT%H%M%S%fZ')
reports=sim.parent.parent/'三维仿真/报告'/run_name
c=dict(camera=json.loads((sim/'resources/camera/camera_profile.json').read_text()),goals=[GOALS[0]]);grid=np.array([(x/10+.05,y/10+.05) for x in range(30) for y in range(20)])
# Enclose tilted chess cylinders and every pusher collision primitive by spheres.
cad=json.loads((sim.parent/'assets/robot/simulation.json').read_text())
Rplate=max([math.dist(q,(0,0,0)) for part in cad['convex_parts'] for q in part['vertices']]+[math.hypot(*cap['position'][:2])+cap['radius']+abs(cap['position'][2])+cap['half_height'] for cap in cad['tip_caps']]);Rpiece=math.hypot(RADIUS_M,HALF_HEIGHT_M);ZONE=GOAL_A_X1;SWEEP=Rplate+2*Rpiece; SAFE=SWEEP+.035
FIELD_ENTRY_HALF_WIDTH = (GOAL_A_Y1-GOAL_A_Y0)/(2*len(CENTERS)) - RADIUS_M - .020
# Even if only the rim touches the goal, the opposite rim can project a full diameter outside.
def clearance(p):return math.hypot(max(0,p[0]-ZONE,-p[0]),max(0,GOAL_A_Y0-p[1],p[1]-GOAL_A_Y1))-SWEEP
# Wall-normal extent of the working blade, including its rounded tips.
blade=np.array([q[:2] for a in cad['convex_parts'] if a['part']=='blade' for q in a['vertices']]);tips=cad['tip_caps']; STOPPING=.018; WALL_BUFFER=.022; LINE_MARGIN=.003
class PushEnd:
 def begin(self,t,p):self.start=t;self.window=[(t,p[0])];self.deadline=t+(max(0,p[0]-.195)/.085)+1.;self.reason=None
 def check(self,t,p,h):
  normal=np.array([math.cos(h),-math.sin(h)]);xs=p[0]+blade@normal;self.wall=min(min(xs),min(p[0]+np.dot(cap['position'][:2],normal)-cap['radius'] for cap in tips));self.back=max(xs);self.window.append((t,p[0]));self.window=[v for v in self.window if t-v[0]<=.81]
  if self.wall<=WALL_BUFFER+STOPPING:self.reason='WALL BUFFER'
  elif self.back<=ZONE-LINE_MARGIN:self.reason='BLADE AT LINE'
  elif abs(wrap(h-math.pi))>.18:self.reason='HEADING DRIFT'
  elif t-self.start>=1 and t-self.window[0][0]>=.7 and self.window[0][1]-p[0]<.012:self.reason='NO PROGRESS'
  elif t>=self.deadline:self.reason='TIME LIMIT'
  return self.reason
class Brain:
 def __init__(self,solver):
  self.slot_views=[];self.recounts=[];self.cargo=set();self.review={};self.review_log=[];self.credited=False
  self.counts=[0]*len(CENTERS);self.slot=None;self.s=solver;self.cam=Camera(c,sim/'resources/detector');self.db={};self.seq=[];self.goal=None;self.load=0;self.prefix=0.;self.ref=-1;self.odo=0.;self.next_plan=0.;self.map_events=[];self.prev=None;self.hold=None;self.cover=np.zeros(len(grid),bool);self.plans=0;self.boxes=[];self.scan=None;self.phase=None;self.delivery=[];self.release=None;self.target_track=None;self.target_best=math.inf;self.target_progress=0.;self.escape_start=None;self.escape_count=0;self.end=PushEnd();self.end.reason=None
 def perceive(self,rgb,p,h,t):
  mat,tf=prepare(rgb[:,:,::-1],(416,320));raw,_=self.cam.detector.forward(mat);self.boxes=postprocess(raw,tf);used=set();cc=c['camera'];rot=np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]]);lens=p+rot@cc['camera_base_position_m'][:2];pose=np.r_[p,h];self.cover|=self.visible(p,h)
  measurements=[];inside=set();review_used=set();slot_centers=[]
  for b in sorted(self.boxes,key=lambda b:-b['confidence']):
   x,y,u,v=b['box'];
   if min(x,y)<1 or u>638 or v>478:continue
   q=self.cam.project([[(x+u)/2,y]],pose)[0]
   if q is None:continue
   q=q-RADIUS_M*(q-lens)/max(1e-9,np.linalg.norm(q-lens));
   if q[0]<=ZONE and GOAL_A_Y0<=q[1]<=GOAL_A_Y1:
    # Temporary count in a single image, never a goal-interior world-map track.
    if self.phase=='BACK' and q[0]>=0 and abs(q[1]-CENTERS[self.slot])<=((GOAL_A_Y1-GOAL_A_Y0)/(2*len(CENTERS))) and all(np.linalg.norm(q-z)>.028 for z in slot_centers):slot_centers.append(q)
    if q[0]<0 or np.linalg.norm(q-p)>1.5:continue
    inside.add(len(measurements))
   else:
    if not(.023<q[0]<2.98 and .023<q[1]<1.977 and np.linalg.norm(q-p)<=1.5):continue
    if self.phase=='BACK':self.observe_retreat(q,t,review_used)
   measurements.append(q)
  # One image, at most one observation per track. Prefer the closest pair globally.
  edges=sorted((np.linalg.norm(q-v['p']),i,k) for i,q in enumerate(measurements) for k,v in self.db.items()
               if not v.get('cleared') and (not v['taken'] or (self.phase!='BACK' and t-v['t']<2)))
  matched=set()
  for d,i,k in edges:
   if d>.085:break
   if k in used or i in matched:continue
   q=measurements[i];v=self.db[k];used.add(k);matched.add(i)
   if i in inside:
    # Two consecutive interior observations of the same spot retire an exterior track.
    # Preserve the exterior estimate until confirmed, and never create an interior track.
    previous=v.get('inside_observation')
    if previous is not None and t-previous[0]<.21 and np.linalg.norm(q-previous[1])<.035:
     v['cleared']=True;self.map_events.append(dict(t=t,track=k,xy=q.tolist(),reason='center observed in goal'))
    v['inside_observation']=(t,q.copy());v['miss']=0
    continue
   v.pop('inside_observation',None)
   v.update(p=q.copy(),hits=v['hits']+1,t=t,miss=0)
  for i,q in enumerate(measurements):
   if i not in matched and i not in inside:
    k=len(self.db);self.db[k]=dict(p=q.copy(),hits=1,t=t,taken=False,miss=0);used.add(k)
  for k,v in self.db.items():
   if k in used or v['taken'] or v.get('cleared'):continue
   blank=self.sees_empty_floor(rgb,v['p'],p,rot)
   v['miss']=v.get('miss',0)+1 if blank else 0
   if v['miss']>=2:
    v['cleared']=True;self.map_events.append(dict(t=t,track=k,xy=v['p'].tolist(),reason='visible empty floor'))
  if self.phase=='BACK' and p[0]>=ZONE+SAFE+.025:
   # Only recount a fully framed slot: project its four corners into the actual image.
   half=((GOAL_A_Y1-GOAL_A_Y0)/(2*len(CENTERS)));yy=CENTERS[self.slot]
   corners=np.array([[x,y,2*HALF_HEIGHT_M] for x in (0,ZONE) for y in (yy-half,yy+half)])
   corners[:,:2]=(corners[:,:2]-p)@rot
   xyz=(corners-cc['camera_base_position_m'])@np.array(cc['R_ground_optical'])
   uv,_=cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),np.asarray(cc['K']),np.asarray(cc['opencv_distortion']))
   uv=uv.reshape(-1,2)
   if np.all(xyz[:,2]>0) and np.all((uv>[12,12])&(uv<[627,467])):self.slot_views.append((t,len(slot_centers)))
 def sees_empty_floor(self,rgb,q,p,rot):
  # Verify the predicted footprint is visible AND looks like bare white field.
  local=(q-p)@rot
  if not (.24<local[0]<1. and np.linalg.norm(local)<1.):return False
  cc=c['camera'];angles=np.arange(8)*math.pi/4
  ring=RADIUS_M*np.column_stack([np.cos(angles),np.sin(angles)])+local
  pts=np.vstack([np.column_stack([ring,np.full(8,z)]) for z in (0,2*HALF_HEIGHT_M)])
  rays=(pts-cc['camera_base_position_m'])@np.asarray(cc['R_ground_optical'])
  if min(rays[:,2])<=0:return False
  uv=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),np.asarray(cc['K']),np.asarray(cc['opencv_distortion']))[0].reshape(-1,2)
  x,y=np.floor(uv.min(axis=0)).astype(int);u,v=np.ceil(uv.max(axis=0)).astype(int)
  if x<5 or y<5 or u>=635 or v>=475:return False
  if any(x<b['box'][2] and u>b['box'][0] and y<b['box'][3] and v>b['box'][1] for b in self.boxes):return False
  patch=rgb[y:v+1,x:u+1].astype(float)
  return np.mean((patch.min(2)>170)&(np.ptp(patch,axis=2)<32))>.95
 def observe_retreat(self,q,t,used):
  nearby=sorted((np.linalg.norm(q-v['p']),k) for k,v in self.review.items() if k not in used)
  if nearby and nearby[0][0]<.035:
   _,k=nearby[0];v=self.review[k]
   if t-v['t']>.31:v['hits']=0
   v.update(p=q.copy(),hits=v['hits']+1,t=t)
  else:
   k=len(self.review);self.review[k]=dict(p=q.copy(),hits=1,t=t)
  used.add(k)
 def finish_review(self,t):
  observations=[v['p'] for v in self.review.values() if v['hits']>=2 and t-v['t']<.61]
  # Match against the pre-review map. A crowded match cannot establish cargo identity.
  snapshot=self.before_retreat
  for q in observations:
   near=[k for k,(xy,_) in snapshot.items() if np.linalg.norm(q-xy)<.065]
   debit=False
   if len(near)==1 and near[0] in self.cargo and self.credited:
    k=near[0];xy,last=snapshot[k]
    outside=math.hypot(max(0.,q[0]-ZONE),max(0.,GOAL_A_Y0-q[1],q[1]-GOAL_A_Y1))
    if np.linalg.norm(q-xy)<.035 and self.hold-last<1. and outside>.015 and sum(np.linalg.norm(z-xy)<.065 for z in observations)==1:
     self.counts[self.slot]-=1;debit=True
   self.review_log.append(dict(t=t,xy=q.tolist(),slot=self.slot,debit=debit))
  counts=[n for ts,n in self.slot_views]
  supported=[min(counts[i:i+3]) for i in range(len(counts)-2)]
  if self.credited and supported and max(supported)>0:
   # Visual estimate, not proof of absence; full framing does not rule out occlusion.
   before=self.counts[self.slot];self.counts[self.slot]=max(supported)
   self.recounts.append(dict(t=t,slot=self.slot+1,before=before,observed=max(supported),views=counts))
  self.slot_views.clear();self.review.clear();self.cargo.clear()
 def visible(self,p,h):
  d=grid-p;co,si=math.cos(h),math.sin(h);a,b=d.T;cc=c['camera'];q=(np.column_stack((co*a+si*b,-si*a+co*b,np.full(len(a),2*HALF_HEIGHT_M)))-cc['camera_base_position_m'])@np.array(cc['R_ground_optical']);z=q[:,2];x,y=(q[:,:2]/np.maximum(.01,z[:,None])).T;r=x*x+y*y;k,l=cc['opencv_distortion'][:2];v=1+k*r+l*r*r;return (z>0)&(abs(x*v*cc['focal_px'])<319.5)&(abs(y*v*cc['focal_px'])<239.5)&(np.linalg.norm(d,axis=1)<=1.5)
 def mapped(self,t):
  # A track has no time-to-live. It remains available until observations
  # prove the old position empty, or the controller explicitly takes it.
  return [k for k,v in self.db.items() if v['hits']>=2 and not v.get('cleared') and not v['taken'] and not v.get('blocked')]
 def candidates(self,t):
  return self.mapped(t)
 def act(self,o):
  v=o['pose'];p=np.array([v['x_m'],v['y_m']]);h=v['yaw_rad'];t=o['time_s'];self.pos=p;self.yaw=h;self.target=None
  self.speed=self.rate=0.
  if self.prev is not None:
   q,a=self.prev;ds=np.linalg.norm(p-q);self.speed=ds/o["dt_s"];self.rate=math.degrees(wrap(h-a))/o["dt_s"];self.odo+=ds;self.prefix+=ds+.35/(math.pi/2)*abs(wrap(h-a))
  self.prev=p,h
  if abs(t-o['image_time_s'])<1e-6:self.perceive(o['rgb'],p,h,t)
  if self.phase=='ESCAPE':
   if t-self.escape_start<.8:return self.cmd('ESCAPE / REVERSE',-.18,0)
   if t-self.escape_start<1.5:return self.cmd('ESCAPE / TURN',0,1.0)
   self.phase=None;self.goal=None;self.seq=[];self.target_track=None;self.ref=-1;self.prefix=0.;self.next_plan=t
   return self.cmd('ESCAPE / REPLAN',0,0)
  ids=self.candidates(t);expired=t+1e-8>=self.next_plan
  if self.phase=='HOLD':
   if t-self.hold<.5:return self.cmd('STOP / '+self.end.reason,0,0)
   self.credited=self.end.back<=ZONE-LINE_MARGIN
   if self.credited:self.counts[self.slot]+=self.load
   self.before_retreat={k:(v['p'].copy(),v['t']) for k,v in self.db.items() if not v.get('cleared')}
   self.phase='BACK';self.release=None
  if self.phase=='BACK':
   if p[0]<ZONE+SAFE+.225:self.release=None;return self.cmd('CLEAR GOAL / REVERSE',-.18,0)
   if self.release is None:self.release=t
   if t-self.release<.4:return self.cmd('CLEAR GOAL / BRAKE',0,0)
   self.finish_review(t)
   ids=self.candidates(t)
   self.delivery=[];self.phase=None;self.goal=None;self.load=0;self.prefix=0.;self.ref=-1;self.hold=None;self.target_track=None
  if self.phase=='IN':
   if self.end.check(t,p,h):self.phase='HOLD';self.hold=t;return self.cmd('STOP / '+self.end.reason,0,0)
   return self.cmd('PUSH TO GOAL / STRAIGHT',.08 if self.end.back<ZONE+.055 else .155,0)
  if (ids or self.load) and (self.goal is None or expired) and self.phase is None:
   ids=sorted(ids,key=lambda k:tuple(self.db[k]['p']))[:60];coords=[p,*[self.db[k]['p'] for k in ids]]
   decision=plan(self.s,self.counts,coords,h,self.load,self.prefix,self.ref,normal_entry=True,centers=CENTERS,bounds=(GOAL_A_Y0,GOAL_A_Y1),piece_radius=RADIUS_M)
   if decision is None:return self.cmd('ALL GOAL SLOTS FULL',0,0)
   self.next_plan=t+1.;self.slot,self.ref,route=decision;self.seq=[ids[j] for j in route];self.goal=np.array([0.,CENTERS[self.slot]]);self.plans+=1;self.scan=None
  if self.goal is None:
   if self.scan is None or abs(wrap(self.scan-h))<.08:
    vals=[(np.count_nonzero(self.visible(p,a)&~self.cover)/(1+abs(wrap(a-h))),a) for a in np.arange(24)*math.pi/12];gain,a=max(vals);self.scan=a if gain>=5 else None
   if self.scan is not None:return self.cmd('SCAN / ROTATE',0,np.clip(3*wrap(self.scan-h),-1.55,1.55))
   candidates=grid[(~self.cover)&(grid[:,0]>.18)&(grid[:,0]<2.82)&(grid[:,1]>.18)&(grid[:,1]<1.82)];dst=min(candidates,key=lambda q:np.linalg.norm(q-p)) if len(candidates) else np.array([1.5,1.]);return self.follow(p,h,dst,'SEARCH')
  if any(self.db[k].get("cleared") for k in self.seq):
   # Do not drive to a location already verified empty between two planner ticks.
   if not ids and not self.load:self.seq=[];self.goal=None
   return self.cmd("MAP UPDATED / WAIT",0,0)
  if self.seq:
   k=self.seq[0];dst=self.db[k]['p'];
   distance=np.linalg.norm(p-dst)
   if self.target_track!=k:
    self.target_track=k;self.target_best=distance;self.target_progress=t;self.escape_count=0
   elif distance<self.target_best-.01:
    self.target_best=distance;self.target_progress=t
   elif self.speed<.02 and t-self.target_progress>1.5:
    if self.escape_count<2:
     self.escape_count+=1;self.escape_start=t;self.phase='ESCAPE'
     self.map_events.append(dict(t=t,track=k,xy=dst.tolist(),reason='motion planner escape'))
     return self.cmd('ESCAPE / START',0,0)
    self.db[k]['blocked']=True
    self.map_events.append(dict(t=t,track=k,xy=dst.tolist(),reason='motion planner no progress'))
    self.seq=[];self.target_track=None;self.goal=None;self.ref=-1;self.prefix=0.;self.next_plan=t
    return self.cmd('MAP UPDATED / TARGET UNREACHABLE',0,0)
   if distance<.095:
    self.seq.pop(0);self.db[k]['taken']=True;self.cargo.add(k);self.load+=1
    if not self.seq:self.phase='DELIVER'
    return self.cmd('PICKUP / ESTIMATE',0,0)
   return self.follow(p,h,dst,'COLLECT')
  if not self.delivery:
   self.delivery=[np.array(q) for q in delivery_path(p,CENTERS[self.slot],half_width=FIELD_ENTRY_HALF_WIDTH)]
  self.phase='DELIVER';self.target=self.delivery[0]
  if len(self.delivery)>1:
   if np.linalg.norm(p-self.target)>.023:return self.follow(p,h,self.target,'DELIVERY LINE')
   self.delivery.pop(0);self.target=self.delivery[0]
  err=wrap(math.pi-h)
  # The motor model has a finite minimum PWM. A 2-degree deadband makes the
  # vehicle hunt around pi instead of entering. Keep the entry nearly normal
  # while allowing the measured yaw rate to settle inside a wider deadband.
  if abs(err)>.05:return self.cmd('ENTRY ALIGN / TURN',0,np.clip(2.6*err,-1.4,1.4))
  if abs(self.rate)>8:return self.cmd('ENTRY ALIGN / BRAKE',0,0)
  self.phase='IN';self.end.begin(t,p)
  if self.end.check(t,p,h):
   self.phase='HOLD';self.hold=t;return self.cmd('STOP / '+self.end.reason,0,0)
  return self.cmd('PUSH TO GOAL / STRAIGHT',.155,0)
 def follow(self,p,h,dst,label):
  self.target=dst;d=dst-p;a=wrap(math.atan2(d[1],d[0])-h);return self.cmd(label+' / TURN',0,np.clip(3*a,-1.55,1.55)) if abs(a)>.12 else self.cmd(label+' / DRIVE',np.clip(2*np.linalg.norm(d),.075,.30),0)
 def cmd(self,state,v,w):
  # Once delivery ends, hold heading through retreat and braking.
  if w and self.phase in ('HOLD','BACK'):
   v=w=0;state='GOAL GUARD / STOP'
  self.state=state;u=WHEEL@np.array([v,0,.11*w]);return dict(motor_pwm=np.rint(np.where(abs(u)>1e-6,np.sign(u)*(18+237*abs(u)/.32),0)).clip(-255,255).astype(int).tolist())
def text(im,s,xy,size=.55,color=(215,229,233)):
 cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
def compose(o,top,b,ref,a,score_labels=None):
 im=np.full((900,1280,3),(30,33,36),np.uint8);rgb=o['rgb'][:,:,::-1].copy();t=o['time_s'];p=b.pos;h=b.yaw
 for i,box in enumerate(b.boxes):
  x,y,u,v=map(round,box['box']);cv2.rectangle(rgb,(x,y),(u,v),(36,240,130),2);cv2.putText(rgb,f"{box['confidence']:.2f}",(x,max(y-3,14)),0,.43,(26,155,50),1,cv2.LINE_AA)
  if score_labels and i in score_labels:
   cv2.putText(rgb,score_labels[i],(x,min(v+14,478)),0,.43,(10,205,255),1,cv2.LINE_AA)
 def panel(pic,x):im[30:450,x:x+640]=cv2.copyMakeBorder(cv2.resize(pic,(560,420)),0,0,40,40,cv2.BORDER_CONSTANT,value=(30,33,36))
 panel(rgb,0);panel(top[:,:,::-1],640);text(im,'01   ONBOARD CAMERA   /   YOLO',(18,21));text(im,'02   OVERHEAD CAMERA   /   PHYSICS',(658,21));text(im,'03   WORLD MODEL   /   VISUAL ESTIMATES',(18,478));text(im,f"04   STATE  /  SEED {board['seed']}  /  CENTER SCORING",(658,478));x0,y0=38,855;z=176
 def xy(v):return (int(x0+v[0]*z),int(y0-v[1]*z))
 cv2.rectangle(im,xy([0,2]),xy([3,0]),(53,58,61),-1)
 for q in grid[b.cover]:cv2.rectangle(im,xy(q+[-.049,.049]),xy(q+[.049,-.049]),(73,81,82),-1)
 cv2.line(im,xy([ZONE,GOAL_A_Y0]),xy([ZONE,GOAL_A_Y1]),(222,181,60),4);path=[p,*[b.db[k]['p'] for k in b.seq]]
 for j,y in enumerate(CENTERS):
  col=(40,75,220) if b.counts[j]>=4 else (105,175,100)
  if b.goal is not None and j==b.slot:col=(60,210,255)
  cv2.line(im,xy([0,y-.065]),xy([0,y+.065]),col,6)
  text(im,str(b.counts[j]),xy([-.13,y-.025]),.43,col)
 if b.goal is not None and b.phase not in ('BACK','HOLD'):
  path.extend(b.delivery or delivery_path(path[-1],CENTERS[b.slot],half_width=FIELD_ENTRY_HALF_WIDTH))
 if len(path)>1:cv2.polylines(im,[np.array(list(map(xy,path)))],False,(82,187,250),2)
 ids=b.mapped(t)
 for k in ids:cv2.circle(im,xy(b.db[k]['p']),4,(130,228,160),-1)
 cv2.arrowedLine(im,xy(p),xy(p+.17*np.array([math.cos(h),math.sin(h)])),(241,194,92),3,tipLength=.35);text(im,'Green: mapped pieces   |   Amber line: plan',(18,883),.47)
 rows=[('SIM CLOCK',f'{t:05.1f} / 120.0 s'),('STATE',b.state),('BASE XY',f'{p[0]:.3f}, {p[1]:.3f} m'),('YAW',f'{math.degrees(h):+.1f} deg'),('TARGET XY','--' if b.target is None else f'{b.target[0]:.2f}, {b.target[1]:.2f} m'),('CAM / MAP',f'{len(b.boxes)} boxes  /  {len(ids)} tracks'),('TRIP',f'{b.load} estimated on plate  /  {len(b.seq)} queued'),('PLANNER',f'{b.plans} solves  /  {b.odo:.2f} m traveled'),('WHEEL PWM','   '.join(map(str,a['motor_pwm']))),('REFEREE ONLY',f'{len(ref.active)} / 32 in home goal')]
 rows.extend([('SPEED / YAW RATE',f'{b.speed:.3f} m/s   {b.rate:+.1f} deg/s'),('GOAL SLOT','--' if b.goal is None else f'{b.slot+1} / {len(CENTERS)}  (estimated: {b.counts[b.slot]})')])
 for i,(k,v) in enumerate(rows):yy=508+i*32;text(im,k,(658,yy),.48,(154,174,180));text(im,v,(847,yy),.62,(142,224,177) if i in (1,9) else (237,237,231))
 return im

def main():
 live=os.environ.get('SIM_LIVE')=='1';window='ChessPushBot - Live Simulation'
 started_at=datetime.now(RECORDING_TIMEZONE)
 details=f"种子{board['seed']}"+("" if appearance=="baseline" else f" {appearance}")
 video_label=recording_label(started_at,"单车",details)
 out=sim.parent.parent/"三维仿真"/"视频"/f"{video_label} {started_at:%H%M%S-%f}"
 vid=out/f"{video_label}.mp4"
 out.mkdir(parents=True);reports.mkdir(parents=True,exist_ok=True);log=[];audit=[];prefix=int(os.environ.get('TEST_SECONDS','120'));positions=np.array([[*p,SPAWN_Z_M] for p in board['points']]);env=Physics(c,positions,car=(*board['start'],.001),appearance=appearance);ref=Referee(c['goals'],32,center_only=True,time_limit=prefix)
 shadow=None
 if score_model:
  from score_shadow import ScoreShadow
  shadow=ScoreShadow(score_model,env)
 # Overview framing only: fill the pane with the complete 3 x 2 m field.
 camid=mujoco.mj_name2id(env.m,mujoco.mjtObj.mjOBJ_CAMERA,'overview');env.m.cam_fovy[camid]=44.
 controls=('LED strips (%)','Window light (%)')
 light_levels=tuple(int(os.environ.get(key,'100')) for key in ('SIM_STRIP_LIGHT','SIM_WINDOW_LIGHT'))
 if any(level<0 or level>200 for level in light_levels):raise SystemExit('Light levels must be 0-200')
 light_changes=[]
 # Evaluate at all 240 Hz physics steps, including motor delay / rotation after braking.
 original=ref.update;breakdown={};checks=dict(turn_steps=0,unsafe_turn_steps=0,min_turn_clearance=999.,protected_turn_contacts=0);steps_seen=0
 def audited(t,poses):
  nonlocal steps_seen
  original(t,poses);new=env.judge_contact_events[steps_seen:];steps_seen+=len(new)
  if abs(env.d.qvel[5])>.08 or any(a['motor_pwm'][j]!=a['motor_pwm'][0] for j in range(1,4)):
   m=breakdown.setdefault(b.state,dict(samples=0,contacts=0,min_clear=999.));m['samples']+=1;cl=clearance(env.d.xpos[env.car]);m['min_clear']=min(m['min_clear'],cl);checks['turn_steps']+=1;checks['min_turn_clearance']=min(checks['min_turn_clearance'],cl);checks['unsafe_turn_steps']+=int(cl<=0)
   for ev in new:
    q=poses[ev['piece_id']][0];dist=math.hypot(max(0,q[0]-ZONE,-q[0]),max(0,GOAL_A_Y0-q[1],q[1]-GOAL_A_Y1));touch=int(ev['role']=='plate' and dist<=Rpiece);checks['protected_turn_contacts']+=touch;m['contacts']+=touch
 ref.update=audited
 with tempfile.TemporaryDirectory() as tmp:
  exe=Path(tmp)/('solver.exe' if os.name=='nt' else 'solver');subprocess.run(['c++','-O3','-std=c++17','balance_solver.cpp','-o',exe],cwd=sim,check=True)
  with subprocess.Popen([exe,'delivery'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as solver,subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x900','-r','5','-i','-','-vf',f'fps={VIDEO_FPS}','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(vid)],stdin=subprocess.PIPE) as enc:
   b=Brain(solver)
   try:
    if live:
     cv2.namedWindow(window,cv2.WINDOW_NORMAL);cv2.resizeWindow(window,960,675)
     if env.room_lighting:
      for label,level in zip(controls,light_levels):cv2.createTrackbar(label,window,level,200,lambda _:None)
    for k in range(prefix*10+1):
     if env.room_lighting and k%2==0:
      levels=tuple(cv2.getTrackbarPos(label,window) for label in controls) if live else light_levels
      if min(levels)<0:break
      if not light_changes or levels!=light_levels:
       light_levels=levels;env.set_room_lighting(*levels)
       light_changes.append(dict(t=env.time,strip_percent=levels[0],window_percent=levels[1]))
     mujoco.mj_kinematics(env.m,env.d);mujoco.mj_camlight(env.m,env.d);o=env.obs();a=b.act(o)
     if shadow and abs(o['time_s']-o['image_time_s'])<1e-6:
      shadow.observe(o,b.boxes)
     if k%2==0 or ref.done:
      im=compose(o,env.render(True),b,ref,a,shadow.overlays if shadow else None);enc.stdin.write(im.tobytes());log.append(dict(t=env.time,pose=o['pose'],state=b.state,pwm=a['motor_pwm'],detections=len(b.boxes),tracks=len(b.mapped(env.time)),route=b.seq.copy(),mapped_pieces={k:b.db[k]['p'].tolist() for k in b.mapped(env.time)},estimated_load=b.load,goal_slot=b.slot,slot_counts=b.counts.copy(),score=len(ref.active),odo=b.odo,plans=b.plans));
      if k==20:
       ok,jpeg=cv2.imencode('.jpg',im)
       if ok:(out/'画面预览.jpg').write_bytes(jpeg.tobytes())
      if live:
       cv2.imshow(window,im)
       if cv2.waitKey(1) in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:break
     if k%150==0:print('sim',env.time,b.state,len(ref.active),flush=True)
     if ref.done or k==prefix*10:break
     n=len(env.judge_contact_events);is_turn=a['motor_pwm'][0]!=a['motor_pwm'][1];x0=len(ref.events);env.step(a,ref)
     # Contact coordinates + full-step poses checked separately below on every rotation step.
     audit.append(dict(t=o['time_s'],state=b.state,phase=b.phase,turn=is_turn,clear=clearance(b.pos),pwm=a['motor_pwm'],finish=b.end.reason,blade_back=getattr(b.end,'back',None),wall=getattr(b.end,'wall',None)))
   finally:
    if live:cv2.destroyAllWindows()
    enc.stdin.close();solver.stdin.close();env.close()
   if enc.wait():raise RuntimeError('video encoding failed')
 if shadow:shadow.save(reports)
 (reports/'运行记录.json').write_text(json.dumps(dict(seed=board['seed'],camera_exposure_ms=env.camera_exposure_ms,board=board,map_events=b.map_events,retreat_reviews=b.review_log,visual_recounts=b.recounts,scoring='center_inside_immediate',checks=checks,breakdown=breakdown,audit=audit,plate_radius=Rplate,safe_x=ZONE+SAFE+.025,result=ref.finish() if ref.done else None,frames=log,lighting=light_changes,video_path=str(vid)),ensure_ascii=False),encoding='utf-8');print('DONE',log[-1])
if __name__=='__main__':main()
