"""Render-only appearance presets for the indoor competition field."""
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np
from field_spec import FIELD, FIELD_DEPTH_M, FIELD_WIDTH_M, WALL_HEIGHT_M


PRESETS = {
    'baseline': None,
    # Onboard RGB fit from the indoor spin recordings. Keep the exposure fixed.
    'overcast': dict(ambient='.41 .42 .42', overhead='.43 .44 .46', side='.135 .15 .17',
                     window='.21 .31 .38', gain=(.94, .97, 1.0), vignette=.045,
                     board_rgba='.895 .883 .788 1', floor_rgba='.918 .922 .821 1'),
    'window-sun': dict(ambient='.19 .19 .19', overhead='.28 .28 .29', side='.78 .72 .60',
                       window='.71 .82 .94', gain=(1.03, 1.01, .98), vignette=.08),
    'warm-room': dict(ambient='.19 .18 .17', overhead='.38 .33 .26', side='.07 .09 .14',
                      window='.15 .19 .26', gain=(1.02, .98, .92), vignette=.11),
    'photo-room': dict(ambient='.36 .37 .38', overhead='.40 .42 .44', side='.23 .21 .19',
                       window='.55 .62 .67', gain=(.98, 1., 1.01), vignette=.06),
}


@lru_cache(maxsize=2)
def field_cloth_texture(source, cloth=True):
    """Fit scoring paint to real camera RGB and optionally add cloth variation."""
    import cv2

    image = cv2.imread(source, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Could not read field artwork: {source}')
    regions = {region["name"]: region for region in FIELD["regions"]}
    # Relative RGB gains from the separate red/blue real paint patches
    # and the previous overcast camera frames. Keep the printed borders.
    for name, gains in (("goal_A", (.846,.897,.909)), ("goal_B", (1.071,1.034,.910))):
        region = regions[name]
        x0,y0,w,h = region["xywh_mm"]
        height,width = image.shape[:2]
        sy,sx = height/(FIELD_DEPTH_M*1000), width/(FIELD_WIDTH_M*1000)
        y = height-round((y0+h)*sy)
        patch = image[y:y+round(h*sy), round(x0*sx):round((x0+w)*sx)]
        sample = np.array(list(bytes.fromhex(region["fill_hex"][1:])[::-1]), dtype=np.int16)
        inside = np.max(np.abs(patch.astype(np.int16)-sample),axis=2) <= 4
        patch[inside] = np.clip(np.rint(patch[inside] * np.asarray(gains[::-1])),0,255).astype(np.uint8)
    if not cloth:
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Could not encode scoring paint texture")
        return encoded.tobytes()
    # In the lab photos the faint end strips and bare cloth are much closer
    # in color than the artwork. Retain their printed geometry and outlines.
    for name, mix in (("side_A", .42), ("side_B", .48)):
        region = regions[name]
        rgb = np.array(list(bytes.fromhex(region["fill_hex"][1:])), dtype=np.float32)
        bgr = rgb[::-1]
        interior = np.max(np.abs(image.astype(np.float32) - bgr), axis=2) <= 2
        image[interior] = np.rint(bgr + mix * (np.array((239, 242, 240)) - bgr)).astype(np.uint8)
    height, width = image.shape[:2]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    broad = .048 * np.sin(4.9*x + 1.5*y) - .023 * np.cos(6.4*y - 1.3*x)
    wrinkle = np.zeros((height, width), dtype=np.float32)
    for start, slope, strength, spread in (
        (.19, .14, .055, .017), (.51, -.08, .044, .019), (.73, .13, .050, .015),
        (.36, -.18, .028, .012), (.86, -.11, .030, .010),
    ):
        center = start + slope * (x-.5) + .018*np.sin(7*x + start*9)
        distance = (y-center) / spread
        wrinkle += strength*distance*np.exp(-.5*distance**2)
    rng = np.random.default_rng(1203)
    low_frequency = cv2.resize(rng.normal(0, .014, (22, 33)).astype(np.float32),
                               (width, height), interpolation=cv2.INTER_CUBIC)
    weave = .014 * np.sin(2*np.pi*(x*width/8 + y*height/19))
    noise = rng.normal(0, .005, (height, width)).astype(np.float32)
    # Multiplication preserves the geometry and colours of the official printed lines.
    factor = 1 + broad + wrinkle + low_frequency + weave + noise
    image = np.clip(np.rint(image * factor[..., None]), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode the field appearance texture')
    return encoded.tobytes()


def add_board_details(box):
    width, depth = FIELD_WIDTH_M, FIELD_DEPTH_M
    for index, x in enumerate((.64, 1.72, 2.54)):
        box(f'wall_south_panel_{index}', (x, .0006, WALL_HEIGHT_M/2), (.0018, .0006, WALL_HEIGHT_M/2),
            '.39 .40 .38', 'room_board', group=0, prefix='')
        box(f'wall_north_panel_{index}', (width-x, depth-.0006, WALL_HEIGHT_M/2),
            (.0015, .0006, WALL_HEIGHT_M/2), '.49 .49 .45', 'room_board', group=0, prefix='')
    for index, y in enumerate((.58, 1.42)):
        box(f'wall_east_panel_{index}', (width-.0006, y, WALL_HEIGHT_M/2),
            (.0006, .0018, WALL_HEIGHT_M/2), '.39 .41 .40', 'room_board', group=0, prefix='')
        box(f'wall_west_panel_{index}', (.0006, depth-y, WALL_HEIGHT_M/2),
            (.0006, .0014, WALL_HEIGHT_M/2), '.48 .49 .46', 'room_board', group=0, prefix='')
    for side, pos, size in (
        ('south', (width/2, .0006, .0016), (width/2, .0006, .0016)),
        ('north', (width/2, depth-.0006, .0014), (width/2, .0006, .0014)),
        ('west', (.0006, depth/2, .0016), (.0006, depth/2, .0016)),
        ('east', (width-.0006, depth/2, .0014), (.0006, depth/2, .0014)),
    ):
        box(f'wall_{side}_base_trim', pos, size, '.40 .41 .38', 'room_board', group=0, prefix='')


def apply_room(model, preset):
    style = PRESETS[preset]
    if style is None:
        return {}
    matched = preset == 'overcast'
    world = model.find('worldbody')
    asset = model.find('asset')
    floor = asset.find("material[@name='field_pdf_material']")
    floor.attrib.update(specular='.19' if matched else '.52',
                        shininess='.08' if matched else '.12', reflectance='0')
    texture = asset.find("texture[@name='field_pdf_texture']")
    generated_assets = {}
    if preset != 'photo-room':
        generated_assets['room_field_cloth.png'] = field_cloth_texture(texture.get('file'), matched)
        texture.set('file', 'room_field_cloth.png')
    if 'floor_rgba' in style:
        # Tint the rendered surface while retaining the competition map texture.
        world.find("geom[@name='field_pdf_visual']").set('rgba', style['floor_rgba'])
    ET.SubElement(asset, 'material', name='room_board',
                  emission='0', specular='.025', shininess='.10', reflectance='0')
    for wall in world.findall("geom"):
        if wall.get('name', '').startswith('wall_'):
            rgba = style.get('board_rgba', '.89 .89 .87 1')
            if matched and wall.get('name') == 'wall_west':
                rgba = '.871 .858 .725 1'
            wall.set('rgba', rgba)
            wall.set('material', 'room_board')

    def box(name, pos, size, rgb, material=None, *, group=3, prefix='room_'):
        attributes = dict(name=prefix+name, type='box', pos=' '.join(map(str, pos)),
                          size=' '.join(map(str, size)), rgba=rgb+' 1',
                          contype='0', conaffinity='0', group=str(group))
        if material:
            attributes['material'] = material
        ET.SubElement(world, 'geom', **attributes)

    ET.SubElement(asset, 'material', name='room_glazing', emission='.20' if matched else '.65', specular='0')
    ET.SubElement(asset, 'material', name='room_plaster', emission='.04' if matched else '.36', specular='.04')
    box('west_wall', (-.65, 1, 1.1), (.05, 1.48, 1.2),
        '.54 .56 .54' if matched else '.78 .78 .74', 'room_plaster')
    box('south_wall', (1.45, -.49, 1.1), (2.1, .045, 1.2),
        '.55 .56 .55' if matched else '.74 .75 .73', 'room_plaster')
    box('south_baseboard', (1.45, -.43, .09), (2.1, .018, .09), '.55 .57 .55')
    box('socket_plate', (1.96, -.433, .36), (.055, .012, .038), '.84 .82 .73')
    for index, center in enumerate((.61, 1.36, 2.11)):
        box(f'window_{index}', (3.59, center, .89), (.025, .345, .89), style['window'], 'room_glazing')
        box(f'window_base_{index}', (3.54, center, .105), (.038, .345, .085), '.26 .31 .33')
        box(f'window_rail_{index}', (3.53, center, .59), (.048, .35, .020), '.15 .18 .18')
    for index, center in enumerate((.25, .99, 1.74, 2.48)):
        box(f'window_mullion_{index}', (3.51, center, .91), (.063, .027, .92), '.13 .15 .15')
    box('window_pillar', (3.50, -.045, 1.1), (.10, .26, 1.15), '.71 .70 .63', 'room_plaster')
    box('north_wall', (1.46, 2.50, 1.11), (2.10, .06, 1.14),
        '.32 .36 .39' if matched else '.65 .65 .61', 'room_plaster')
    box('north_cabinet', (1.10, 2.32, .43), (.70, .08, .43), '.13 .14 .14')
    box('north_cabinet_top', (1.10, 2.30, .88), (.72, .10, .022), '.30 .30 .27')
    for index, center in enumerate((.67, 1.08, 1.48)):
        box(f'cabinet_handle_{index}', (center, 2.225, .69), (.065, .012, .01), '.39 .41 .40')
    if matched:
        add_board_details(box)
        # Dark, varied vertical background patches seen above the boards.
        # Their world orientation is a rendering approximation.
        for index, (x, half_width, color) in enumerate((
            (.30, .20, '.13 .20 .25'), (.77, .16, '.29 .38 .43'),
            (1.16, .13, '.12 .16 .19'), (1.58, .20, '.24 .31 .37'),
            (2.08, .18, '.14 .21 .28'), (2.58, .15, '.30 .40 .47'),
        )):
            box(f'north_glazing_{index}', (x, 2.39, .91), (half_width, .014, .61),
                color, 'room_glazing')
            box(f'north_mullion_{index}', (x-half_width, 2.36, .91), (.024, .019, .61),
                '.10 .13 .15', 'room_plaster')
        for index, y in enumerate((.28, .59, .92, 1.41, 1.68, 1.88)):
            box(f'west_divider_{index}', (-.56, y, .90), (.025, .024, .70),
                '.23 .25 .26', 'room_plaster')

    key = world.find("light[@name='field_overhead_key']")
    direct_sun = preset in ('window-sun', 'photo-room')
    key.attrib.update(ambient=style['ambient'], diffuse='0 0 0', specular='0 0 0',
                      castshadow='false')
    ET.SubElement(asset, 'material', name='room_strip_diffuser', emission='.72', specular='0')
    channels = tuple(map(float, style['overhead'].split()))
    strip_color = ' '.join(f'{channel/max(channels):.3f}' for channel in channels)
    specular = ' '.join(f'{channel/3:.3f}' for channel in channels)
    for row, row_y in enumerate((.36, 1.54)):
        row_gain = (1.12, .88)[row] if matched else 1
        diffuse = ' '.join(f'{channel*row_gain/4:.3f}' for channel in channels)
        box(f'strip_diffuser_{row}', (1.55, row_y, 1.62), (1.24, .032, .014),
            strip_color, 'room_strip_diffuser')
        for sample, sample_x in enumerate((.52, 1.55, 2.58)):
            ET.SubElement(world, 'light', name=f'room_strip_{row}_{sample}',
                          pos=f'{sample_x} {row_y} 1.59', dir='0 0 -1', directional='false',
                          diffuse=diffuse, specular=specular, ambient='0 0 0',
                          attenuation='1 0 .08', cutoff='80', exponent='0',
                          castshadow='true' if not direct_sun and (row, sample)==(0, 1) else 'false')
    fill = world.find("light[@name='field_overhead_fill']")
    fill.attrib.update(pos='3.2 .44 1.9', dir='-.76 .21 -.62', diffuse=style['side'],
                       specular=style['side'], castshadow='true' if direct_sun else 'false')
    model.find('visual/quality').set('shadowsize', '2048')
    return generated_assets


def camera_response(preset, shape):
    style = PRESETS[preset]
    if style is None:
        return None
    height, width = shape
    row = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    col = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    vignette = 1-style['vignette']*(row**2+col**2)*.5
    return vignette[..., None]*np.asarray(style['gain'], dtype=np.float32)
