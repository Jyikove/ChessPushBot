"""Private MuJoCo runner: finite four-wheel PWM force/slip model; no velocity targets."""
import os,sys,math,xml.etree.ElementTree as E
from collections import deque
from copy import deepcopy
from pathlib import Path
import numpy as np,mujoco,cv2
ROOT=Path(__file__).resolve().parents[1]
from sim003_scene import scene_xml
from camera_alignment_adapter import load_profile,apply_scene,warp
from core import WHEEL,validate_action
from room_appearance import apply_room,camera_response
from photo_room import apply_photos

# CAD assembly estimate for the PCB top-surface center, in the simulation
# chassis frame (+X forward, +Y left, +Z up), in metres.
IMU_MOUNT_BODY_M = (-0.0255, 0.0, 0.126877)
WHEEL_FLOOR_SOLREF = (.10, 1.)
PHYSICS_SUBSTEPS = 2
DRIVE_HZ = 240
DEFAULT_CAMERA_EXPOSURE_MS = 25.

def wheel_force(pwm, speed, deadband, limit, rotation, velocity):
 effective=np.sign(pwm)*np.maximum(0,abs(pwm)-deadband)/(255-deadband)*limit
 speed+=(effective-speed)*(1-math.exp(-1/240/.09))
 body_velocity=rotation.T@velocity[:3]
 slip=speed-WHEEL@np.array([body_velocity[0],body_velocity[1],.11*velocity[5]])
 wrench=WHEEL.T@np.clip(8*slip,-.65,.65)
 return rotation@np.array([wrench[0],wrench[1],0]),.11*wrench[2]

class Physics:
 def __init__(self,c,positions,car=(1.5,1.,.001),yaw=0,render=True,appearance='baseline',opponent=None,
              *,physics_substeps=PHYSICS_SUBSTEPS,wheel_floor_solref=WHEEL_FLOOR_SOLREF):
  self.c=c;self.car_start=car;self.positions=positions
  self.camera_exposure_ms = float(os.environ.get("SIM_CAMERA_EXPOSURE_MS", DEFAULT_CAMERA_EXPOSURE_MS))
  if not 0 <= self.camera_exposure_ms <= 200:
   raise ValueError("SIM_CAMERA_EXPOSURE_MS must be between 0 and 200")
  intervals = math.ceil(self.camera_exposure_ms * DRIVE_HZ / 1000)
  self.exposure_history = deque(maxlen=intervals + 1) if render and intervals else None
  self.exposure_data = None
  wheel_response=c.get('wheel_response',{})
  self.wheel_deadband=np.asarray(wheel_response.get('deadband_pwm',18),dtype=float)
  self.wheel_max_speed=np.asarray(wheel_response.get('max_speed_m_s',.32),dtype=float)
  xml=E.fromstring(scene_xml(ROOT.parent/'assets/robot',position=car,pieces=positions,yaw=yaw))
  self.physics_substeps=physics_substeps
  xml.find('option').set('timestep',str(1/(240*self.physics_substeps)))
  # Static fixed camera, gimbal posture represented explicitly by published extrinsics.
  for name in ['pan','tilt']:
   joint=xml.find('.//joint[@name="'+name+'"]');parent=xml.find('.//body[@name="'+('pan_body' if name=='pan' else 'tilt_body')+'"]');parent.remove(joint)
  xml.remove(xml.find('actuator'))
  profile,self.map,rf=load_profile(ROOT/'resources/camera')
  profile.update(c['camera'])
  tilt=xml.find('.//body[@name="tilt_body"]');E.SubElement(tilt,'camera',name='onboard')
  apply_scene(xml,profile,rf)
  world=xml.find('worldbody')
  E.SubElement(world.find("body[@name='car']"),'site',name='imu_body',
               pos=' '.join(map(str,IMU_MOUNT_BODY_M)),size='.001',rgba='0 0 0 0',group='5')
  if opponent is not None:
   start,heading=opponent
   second=deepcopy(world.find("body[@name='car']"))
   for node in second.iter():
    if 'name' in node.attrib:node.set('name',node.get('name')+'_B')
   second.set('pos',' '.join(map(str,start)))
   second.set('quat',f'{math.cos(heading/2)} 0 0 {math.sin(heading/2)}')
   world.append(second)
  sensors=E.SubElement(xml,'sensor')
  suffixes=('','_B') if opponent is not None else ('',)
  wheel_floor_contacts=E.SubElement(xml,'contact') if wheel_floor_solref is not None else None
  for suffix in suffixes:
   E.SubElement(sensors,'accelerometer',name='imu_accel'+suffix,site='imu_body'+suffix)
   if wheel_floor_contacts is not None:
    # Keep the original wheel friction and impedance, with a separate
    # response time and damping ratio for the wheel–floor pairs.
    for wheel in range(4):
     E.SubElement(wheel_floor_contacts,'pair',geom1='floor',geom2=f'support_{wheel}{suffix}',
                  condim='3',friction='.03 .03 .001 .0001 .0001',
                  solimp='.95 .99 .001 .5 2',solref=' '.join(map(str,wheel_floor_solref)))
  assets=apply_room(xml,appearance);self.camera_gain=camera_response(appearance,self.map.shape[:2])
  E.SubElement(world,'camera',name='overview',pos='1.5 1 3',xyaxes='1 0 0 0 1 0',fovy='60')
  if appearance=='photo-room':
   folder=os.environ.get('SIM_PHOTO_DIR',ROOT.parent.parent/'field-calibration/data/images')
   assets.update(apply_photos(xml,folder,ROOT/'resources/room/background.png'))
  for element in xml.findall('asset/*[@file]'):
   if element.get('file') in assets:continue
   source=Path(element.get('file'));name=element.get('name')+source.suffix
   assets[name]=source.read_bytes();element.set('file',name)
  self.m=mujoco.MjModel.from_xml_string(E.tostring(xml,encoding='unicode'),assets=assets);self.d=mujoco.MjData(self.m)
  self.accel_addresses=tuple(int(self.m.sensor(name).adr[0]) for name in ('imu_accel','imu_accel_B')[:1+(opponent is not None)])
  self.accel_windows=[[] for _ in self.accel_addresses]
  self.room_lighting=appearance!='baseline'
  if self.room_lighting:
   light_names=[mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_LIGHT,index) for index in range(self.m.nlight)]
   self.strip_lights=[index for index,name in enumerate(light_names) if name and name.startswith('room_strip_')]
   self.window_light=light_names.index('field_overhead_fill')
   self.ambient_light=light_names.index('field_overhead_key')
   self.light_diffuse=self.m.light_diffuse.copy()
   self.light_specular=self.m.light_specular.copy()
   self.light_ambient=self.m.light_ambient[self.ambient_light].copy()
  self.soft_light=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_LIGHT,'field_overhead_fill') if appearance=='photo-room' else None
  for _ in range(240):self._advance_physics()
  self.d.time=0;self.d.qvel[:]=0;self.d.qacc_warmstart[:]=0;mujoco.mj_forward(self.m,self.d)
  if self.exposure_history is not None:
   self.exposure_history.clear()
   self.exposure_history.append(self.d.qpos.copy())
   self.exposure_data = mujoco.MjData(self.m)
  self.car=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_BODY,'car');self.pieces=[mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_BODY,f'piece_{i:02}') for i in range(len(positions))]
  self.renderer=mujoco.Renderer(self.m,height=960,width=1280) if render else None;self.opt=mujoco.MjvOption();self.opt.geomgroup[:]=[1,1,0,0,0,0]
  self.onboard_opt=mujoco.MjvOption();self.onboard_opt.geomgroup[:]=[1,1,0,1,0,0]
  self.wheel_speed=np.zeros(4);self.delay=[];self.u=np.zeros(4);self.max_force=0;self.steps=0;self.contacts=0;self.rgb=None;self.image_time=0;self.last_control_contacts=set();self.judge_contact_events=[];self.robot_piece_contacts=0;self.first_robot_piece_contact=None
 def set_room_lighting(self,strip_percent,window_percent):
  strip,window=strip_percent/100,window_percent/100
  for channel,original in ((self.m.light_diffuse,self.light_diffuse),(self.m.light_specular,self.light_specular)):
   channel[self.strip_lights]=original[self.strip_lights]*strip
   channel[self.window_light]=original[self.window_light]*window
  self.m.light_ambient[self.ambient_light]=self.light_ambient*(.25+.45*strip+.30*window)
 def pose(self):
  p=self.d.xpos[self.car];r=self.d.xmat[self.car].reshape(3,3)
  return dict(x_m=float(p[0]),y_m=float(p[1]),yaw_rad=math.atan2(r[1,0],r[0,0]),time_s=self.time)
 @property
 def time(self):return self.steps/240
 def truth(self):return [(self.d.xpos[i].copy(),self.d.xmat[i].reshape(3,3).copy()) for i in self.pieces]
 def render(self,overview=False,*,camera='onboard'):
  if overview:
   self.renderer.update_scene(self.d,camera='overview',scene_option=self.opt)
   return cv2.resize(self.renderer.render(),(640,480))
  history = self.exposure_history
  if (history is None or len(history) < 2
      or not np.array_equal(history[-1], self.d.qpos)):
   raw = self._render_onboard(self.d, camera)
  else:
   # Integrate the exposure ending at this frame's timestamp. Render from
   # scratch data so exposure samples cannot affect contacts or IMU output.
   positions = np.asarray(history)
   ages = (len(positions) - 1 - np.arange(len(positions))) * (1000 / DRIVE_HZ)
   durations = np.minimum(ages[:-1], self.camera_exposure_ms) - ages[1:]
   weights = np.r_[durations[0], durations[:-1] + durations[1:], durations[-1]]
   mix = np.zeros((self.renderer.height,self.renderer.width,3), dtype=np.float32)
   for pose, weight in zip(positions, weights, strict=True):
    if weight <= 0:
     continue
    self.exposure_data.qpos[:] = pose
    mujoco.mj_fwdPosition(self.m, self.exposure_data)
    mix += self._render_onboard(self.exposure_data, camera) * np.float32(weight)
   raw = np.rint(mix / weights.sum()).astype(np.uint8)
  rgb = warp(raw,self.map)
  return rgb if self.camera_gain is None else np.clip(np.rint(rgb*self.camera_gain),0,255).astype(np.uint8)
 def _render_onboard(self, data, camera):
  self.renderer.update_scene(data,camera=camera,scene_option=self.onboard_opt)
  image = self.renderer.render()
  if self.soft_light is None or not np.any(self.m.light_diffuse[self.soft_light]):
   return image
  light=self.soft_light;direction=self.m.light_dir[light].copy();mix=image.astype(np.float32)
  try:
   offsets=((-0.08,-0.05),(-0.14,0.04),(0.08,-0.05),(0.14,0.04))
   for horizontal,vertical in offsets:
    shifted=direction+np.array([0,horizontal,vertical]);self.m.light_dir[light]=shifted/np.linalg.norm(shifted)
    mujoco.mj_camlight(self.m,data)
    self.renderer.update_scene(data,camera=camera,scene_option=self.onboard_opt)
    mix+=self.renderer.render()
  finally:
   self.m.light_dir[light]=direction;mujoco.mj_camlight(self.m,data)
  return np.rint(mix/(len(offsets)+1)).astype(np.uint8)
 def obs(self):
  if self.rgb is None or self.steps%48==0:self.rgb=self.render();self.image_time=self.time
  return dict(time_s=self.time,dt_s=.1,rgb=self.rgb.copy(),image_time_s=self.image_time,pose=self.pose())
 def sample_accel_x(self):
  # Keep ~100 Hz samples in each 10 Hz control packet so impacts survive batching.
  if (self.steps*100)//240 != ((self.steps-1)*100)//240:
   for address,window in zip(self.accel_addresses,self.accel_windows,strict=True):
    window.append(float(self.d.sensordata[address]))
 def _advance_physics(self):
  # Hold each 240 Hz drive update through the finer contact integration.
  mujoco.mj_step(self.m,self.d,nstep=self.physics_substeps)
  if self.exposure_history is not None:
   self.exposure_history.append(self.d.qpos.copy())
 def step(self,a,ref):
  self.accel_windows[0].clear()
  self.last_control_contacts=set();u=np.array(validate_action(a));self.delay.append((self.steps+6,u))
  for _ in range(24):
   while self.delay and self.delay[0][0]<=self.steps:_,self.u=self.delay.pop(0)
   fw,torque=wheel_force(self.u,self.wheel_speed,self.wheel_deadband,self.wheel_max_speed,
                        self.d.xmat[self.car].reshape(3,3),self.d.qvel[:6])
   self.d.xfrc_applied[:]=0;self.d.xfrc_applied[self.car,:3]=fw;self.d.xfrc_applied[self.car,5]=torque
   self.max_force=max(self.max_force,float(np.linalg.norm(fw)))
   self._advance_physics();self.steps+=1
   self.sample_accel_x()
   self.contacts+=sum(1 for x in self.d.contact if ('piece_' in (mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,int(x.geom1)) or '') or 'piece_' in (mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,int(x.geom2)) or '')))
   for contact in self.d.contact:
    a,b=int(contact.geom1),int(contact.geom2);ba,bb=int(self.m.geom_bodyid[a]),int(self.m.geom_bodyid[b])
    if (ba in self.pieces and bb>0 and bb not in self.pieces) or (bb in self.pieces and ba>0 and ba not in self.pieces):
     piece_id=self.pieces.index(ba if ba in self.pieces else bb);robot_geom=b if ba in self.pieces else a;name=mujoco.mj_id2name(self.m,mujoco.mjtObj.mjOBJ_GEOM,robot_geom)or'';role='wheel'if name.startswith('support_')else('chassis'if name=='chassis_collision'else('plate'if name.startswith('v5_')else'other_robot'));self.judge_contact_events.append(dict(time_s=self.time,piece_id=piece_id,robot_geom=name,role=role,point=contact.pos.tolist()))
     self.last_control_contacts.add(self.pieces.index(ba if ba in self.pieces else bb));self.robot_piece_contacts+=1
     if self.first_robot_piece_contact is None:self.first_robot_piece_contact=self.time
   if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):raise RuntimeError('nonfinite_or_engine_warning')
   ref.update(self.time,self.truth())
   if ref.done:break
 def close(self):
  if self.renderer:self.renderer.close()
