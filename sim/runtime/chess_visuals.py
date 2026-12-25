"""Per-piece meshes with a collision cylinder and massless artwork visuals."""
from pathlib import Path
import json,hashlib,xml.etree.ElementTree as E
from piece_spec import SPEC,RADIUS_M,HALF_HEIGHT_M,MASS_KG,inertia,identity

def add_chess_visuals(model,asset_dir):
    folder=Path(__file__).resolve().parents[1]/'resources/chess';metadata=json.loads((folder/'chess_manifest.json').read_text(encoding='utf-8'));asset=model.find('asset')
    bodies=[b for b in model.findall('.//body') if b.get('name','').startswith('piece_')]
    if not 1<=len(bodies)<=32:raise ValueError('one to32 independent chess bodies required')
    body_indices={p['mesh_parts']['body'] for p in metadata['pieces'][:len(bodies)]}
    finish=SPEC['body_finish']
    E.SubElement(asset,'material',name='chess_body_gloss',emission='0',
                 specular=str(finish['mujoco_specular']),shininess=str(finish['mujoco_shininess']))
    used=sorted({mesh for i in range(len(bodies)) for mesh in metadata['pieces'][i]['mesh_parts'].values()})
    for index in used:
        info=metadata['meshes'][str(index)];file=folder/info['file']
        if hashlib.sha256(file.read_bytes()).hexdigest()!=info['sha256']:raise ValueError('chess visual asset hash mismatch')
        mesh_asset=E.SubElement(asset,'mesh',name=f'chess_visual_{index:02}',file=str(file))
        if index in body_indices:
            mesh_asset.set('smoothnormal','true')
    for i,body in enumerate(bodies):
        info=metadata['pieces'][i]
        if any(info[k]!=v for k,v in identity(i).items()):raise ValueError('piece identity/order mismatch')
        collision=body.find('geom');collision.set('size',f'{RADIUS_M} {HALF_HEIGHT_M}');collision.set('rgba','0 0 0 0');collision.set('group','2')
        inertial=body.find('inertial');inertial.set('mass',str(MASS_KG));inertial.set('diaginertia',' '.join(map(str,inertia())))
        for part,index in info['mesh_parts'].items():
            mesh=metadata['meshes'][str(index)]
            geom=E.SubElement(body,'geom',name=f'piece_{i:02}_visual_{part}',type='mesh',mesh=f'chess_visual_{index:02}',rgba=' '.join(map(str,mesh['rgba'])),contype='0',conaffinity='0',mass='0',group='0')
            if part=='body':
                geom.set('material','chess_body_gloss')
