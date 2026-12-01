import csv
from pathlib import Path
import h5py
import numpy as np

CONTACT_NAMES = {0:'No Contact',1:'Self Contact',2:'Another Person',3:'Portable Object',4:'Stationary Object'}
HAND_NAMES = {0:'Left',1:'Right'}
DET_COLUMNS = ['frame','hand_id','side','side_name','contact_state','contact_name','score','x1','y1','x2','y2','cx','cy','cx_norm','cy_norm','offset_mag','offset_dx','offset_dy']
TRAJ_COLUMNS = ['frame','detected','side','contact_state','contact_name','score','cx','cy','cx_norm','cy_norm','dx','dy','dx_norm','dy_norm']
OBJ_COLUMNS = ['frame','object_id','score','x1','y1','x2','y2','cx','cy','cx_norm','cy_norm']

class HandDetectionExporter:
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames = {}
        self.objects = {}

    def add(self, frame_name, hand_dets, width, height, obj_dets=None):
        detections = []
        if hand_dets is not None:
            arr = np.asarray(hand_dets)
            if arr.size:
                for det in np.atleast_2d(arr):
                    if len(det) < 10:
                        raise ValueError(f'Detection mano con {len(det)} colonne; attese >=10')
                    x1,y1,x2,y2 = map(float, det[:4])
                    score = float(det[4]); contact = int(round(float(det[5]))); side = int(round(float(det[9])))
                    cx,cy = (x1+x2)/2,(y1+y2)/2
                    detections.append(dict(side=side,side_name=HAND_NAMES.get(side,'Unknown'),contact_state=contact,
                        contact_name=CONTACT_NAMES.get(contact,'Unknown'),score=score,x1=x1,y1=y1,x2=x2,y2=y2,
                        cx=cx,cy=cy,cx_norm=cx/width,cy_norm=cy/height,offset_mag=float(det[6]),offset_dx=float(det[7]),offset_dy=float(det[8])))
        detections.sort(key=lambda d:d['score'],reverse=True)
        self.frames[frame_name] = detections
        objects=[]
        if obj_dets is not None:
            arr=np.asarray(obj_dets)
            if arr.size:
                for det in np.atleast_2d(arr):
                    if len(det)<5:
                        raise ValueError(f'Detection oggetto con {len(det)} colonne; attese >=5')
                    x1,y1,x2,y2=map(float,det[:4]); score=float(det[4]); cx=(x1+x2)/2;cy=(y1+y2)/2
                    objects.append(dict(score=score,x1=x1,y1=y1,x2=x2,y2=y2,cx=cx,cy=cy,
                        cx_norm=cx/width,cy_norm=cy/height))
        objects.sort(key=lambda d:d['score'],reverse=True)
        self.objects[frame_name]=objects

    def save(self):
        frame_names=sorted(self.frames)
        all_rows=[]; trajectory=[]; object_rows=[];prev=None
        for name in frame_names:
            detections=self.frames[name]
            for hand_id,d in enumerate(detections):
                all_rows.append(dict(frame=name,hand_id=hand_id,**d))
            for object_id,d in enumerate(self.objects.get(name,[])):
                object_rows.append(dict(frame=name,object_id=object_id,**d))
            if detections:
                d=detections[0]
                row=dict(frame=name,detected=1,side=d['side'],contact_state=d['contact_state'],contact_name=d['contact_name'],
                    score=d['score'],cx=d['cx'],cy=d['cy'],cx_norm=d['cx_norm'],cy_norm=d['cy_norm'],
                    dx=np.nan,dy=np.nan,dx_norm=np.nan,dy_norm=np.nan)
                if prev is not None and prev['side']==d['side']:
                    for k,v in [('cx','dx'),('cy','dy'),('cx_norm','dx_norm'),('cy_norm','dy_norm')]:
                        row[v]=d[k]-prev[k]
                prev=d
            else:
                row=dict(frame=name,detected=0,side=-1,contact_state=-1,contact_name='Missing',score=np.nan,
                    cx=np.nan,cy=np.nan,cx_norm=np.nan,cy_norm=np.nan,dx=np.nan,dy=np.nan,dx_norm=np.nan,dy_norm=np.nan)
                prev=None
            trajectory.append(row)
        def write_csv(filename,columns,rows):
            with (self.output_dir/filename).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(rows)
        write_csv('hand_detections.csv',DET_COLUMNS,all_rows)
        write_csv('hand_trajectory.csv',TRAJ_COLUMNS,trajectory)
        write_csv('object_detections.csv',OBJ_COLUMNS,object_rows)
        def float_matrix(rows,cols):
            return np.asarray([[r[c] for c in cols] for r in rows],dtype=np.float32).reshape(-1,len(cols))
        with h5py.File(self.output_dir/'hand_tracking.h5','w') as h5:
            dtype=h5py.string_dtype(encoding='utf-8')
            h5.attrs['source']='ddshan/hand_object_detector'
            h5.attrs['coordinate_system']='2D image pixels'
            h5.attrs['contact_labels']='0=No Contact,1=Self Contact,2=Another Person,3=Portable Object,4=Stationary Object'
            frames=h5.create_group('frames');frames.create_dataset('names',data=frame_names,dtype=dtype)
            hands=h5.create_group('hands');hands.create_dataset('frame',data=[r['frame'] for r in all_rows],dtype=dtype)
            hand_cols=['hand_id','side','contact_state','score','x1','y1','x2','y2','cx','cy','cx_norm','cy_norm','offset_mag','offset_dx','offset_dy']
            hands.create_dataset('detections',data=float_matrix(all_rows,hand_cols));hands.attrs['columns']=','.join(hand_cols)
            objects=h5.create_group('objects');objects.create_dataset('frame',data=[r['frame'] for r in object_rows],dtype=dtype)
            obj_cols=['object_id','score','x1','y1','x2','y2','cx','cy','cx_norm','cy_norm']
            objects.create_dataset('detections',data=float_matrix(object_rows,obj_cols));objects.attrs['columns']=','.join(obj_cols)
            traj=h5.create_group('trajectory')
            for key in ['detected','side','contact_state']:
                traj.create_dataset(key,data=np.asarray([r[key] for r in trajectory],dtype=np.int32))
            for key in ['score','cx','cy','cx_norm','cy_norm','dx','dy','dx_norm','dy_norm']:
                traj.create_dataset(key,data=np.asarray([r[key] for r in trajectory],dtype=np.float32))
        print(f'\n[EXPORT] Frame: {len(frame_names)}')
        print(f'[EXPORT] Detection mani: {len(all_rows)}')
        print(f'[EXPORT] Detection oggetti: {len(object_rows)}')
        print(f'[EXPORT] CSV e HDF5 salvati in: {self.output_dir}')
