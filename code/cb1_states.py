"""CB1 item 3b: state pictures for the render-LoRA (the schematic of code/sys_schematic.py, imported unchanged) on cube_stacks.

sys_schematic already has a cube branch: kinds() -> 'box' for scenario cube_stacks, box_mesh(size_m) = a box of the converter's
size_m extents, AXIS-ALIGNED WITH THE WORLD AXES in the first annotated frame (origin = the Gaussian centroid), rotated by the
label quaternion (rotation since the first annotated frame). Colours = mean RGB in each object's DAM4SAM mask at the first look
frame (cubes: t_turn, annotated index 0). This script draws, for the same 3 DEV recordings as cb1_t0_cube.py (indices 0, 10, 20
of the sorted 108 kept), the ground-truth state picture at t_return for camera A (the picture the LoRA would be given) and
measures how well the box footprints fit: per-object IoU of the drawn id map with the DAM4SAM mask, camera A at t_turn and
at t_return, and all 4 cameras at t_turn. No outcome is used; no picture is read by any read-out here.

    OMP_NUM_THREADS=2 PYTHONPATH= $B/env/rfr/bin/python code/cb1_states.py    -> sys/states_cube/GT/<scene __>/<camA>/<t_return>.png,
                                                                              cube/cb1/states_iou.json, cube/cb1/states_sheet_<scene>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, '/pscratch/sd/b/bobby/rfr_b/oov2/code')
import cb1_lib as L  # noqa: E402

ROOT = Path(L.OO + '/sys/states_cube/GT')


def main():
    L.tripwire()
    import sys_schematic as S
    import cb1_t0_cube as T
    dev = set(L.dev_list())
    out, rows = {}, []
    for sc in T.scenes3():
        assert sc in dev
        meta, z = S.scene_files(sc)
        assert meta['scenario'] == 'cube_stacks'
        fr = L.readout_frames()[sc]; camA, tt, tr = fr['camera'], int(fr['t_turn']), int(fr['t_return'])
        cams = list(meta['cameras']['cam_id'])
        cols, src = S.colours_for(sc, meta, camA, S.first_look_frame(sc, meta, None))
        res = {}
        for cam in cams:
            ci = cams.index(cam)
            for tag, f in (('t_turn', tt), ('t_return', tr)):
                if tag == 't_return' and cam != camA:
                    continue
                fi = meta['frames'].index(f)
                pos, quat, nfill = S.gt_pose(z, fi)
                img, idm = S.draw(S.objects_for(meta, pos, quat, cols), z['K'][ci], z['w2c'][ci], ids=True)
                mk = np.asarray(Image.open(S.mask_path(sc, cam, f)).convert('RGB'))
                for k, o in enumerate(meta['objects']):
                    m = np.all(mk == S.key_rgb(o), axis=2); d = idm == o['id']
                    iou = float((m & d).sum() / max((m | d).sum(), 1)) if m.sum() else None
                    rows.append(dict(scene=sc, cam=cam, cam_A=cam == camA, tag=tag, frame=f, object=o['id'], type=o['type'],
                                     mask_px=int(m.sum()), drawn_px=int(d.sum()), iou=iou))
                if cam == camA and tag == 't_return':
                    p = ROOT / sc.replace('/', '__') / camA / ('%05d.png' % tr)
                    S.atomic_png(img, p)
                    rgb = np.asarray(Image.open(S.rgb_path(sc, camA, tr)).convert('RGB'))
                    sheet = np.concatenate([rgb, img, (np.asarray(Image.fromarray(mk)) * 1).astype(np.uint8)], 1)
                    Image.fromarray(sheet).save(L.CU + '/cb1/states_sheet_%s.png' % sc.split('/')[-1])
                    res['picture'] = str(p); res['filled_invalid'] = nfill
        res['colour_source'] = src
        out[sc] = res
    def q(sel):
        v = [r['iou'] for r in rows if sel(r) and r['iou'] is not None]
        return dict(n=len(v), median=float(np.median(v)) if v else None, mean=float(np.mean(v)) if v else None,
                    share_ge_0_5=float(np.mean(np.array(v) >= 0.5)) if v else None)
    summ = dict(note='box footprint IoU vs DAM4SAM masks (cube_stacks, 3 DEV recordings); bowling acceptance used pin/ball IoU',
                camA_t_turn_cubes=q(lambda r: r['cam_A'] and r['tag'] == 't_turn' and r['type'] == 'cube'),
                camA_t_return_cubes=q(lambda r: r['cam_A'] and r['tag'] == 't_return' and r['type'] == 'cube'),
                all_cams_t_turn_cubes=q(lambda r: r['tag'] == 't_turn' and r['type'] == 'cube'),
                other_objects_t_turn=q(lambda r: r['tag'] == 't_turn' and r['type'] != 'cube'),
                per_scene=out, rows=rows)
    json.dump(summ, open(L.CU + '/cb1/states_iou.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('rows',)}, indent=1))


def draw_all():
    """--all (NOT run by CB1): the GT state picture at t_return, camera A, for every kept DEV recording (what the 314 staged
    LORA_GT_CUBE units of jobs/run_cube_cb1/lora_gt need; a unit whose picture is missing FAILS by design). Never overwrites."""
    L.tripwire()
    import sys_schematic as S
    n = 0
    for sc in sorted(L.kept()):
        meta, z = S.scene_files(sc)
        fr = L.readout_frames()[sc]; camA, tr = fr['camera'], int(fr['t_return'])
        p = ROOT / sc.replace('/', '__') / camA / ('%05d.png' % tr)
        if p.exists():
            continue
        cols, _ = S.colours_for(sc, meta, camA, S.first_look_frame(sc, meta, None))
        pos, quat, _ = S.gt_pose(z, meta['frames'].index(tr))
        S.atomic_png(S.draw(S.objects_for(meta, pos, quat, cols), z['K'][list(meta['cameras']['cam_id']).index(camA)],
                            z['w2c'][list(meta['cameras']['cam_id']).index(camA)]), p)
        n += 1
    print('GT state pictures written', n, 'in', ROOT)


if __name__ == '__main__':
    draw_all() if '--all' in sys.argv else main()
