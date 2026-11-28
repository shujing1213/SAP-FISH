from __future__ import annotations
from image_processing._settings import value as _sap_value, workspace as _sap_workspace
from datetime import datetime
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
try:
    import czifile
except ImportError:
    print("\nERROR: Python package 'czifile' is required.\nInstall it with:\n\n    python -m pip install czifile\n", file=sys.stderr)
    raise
try:
    import napari
except ImportError:
    print('\nERROR: Python package \'napari\' is required.\nInstall it with:\n\n    python -m pip install "napari[all]"\n', file=sys.stderr)
    raise
PROJECT_ROOT = Path(_sap_workspace)
RAW_DIR = PROJECT_ROOT / 'data_raw'
OUTPUT_PARENT = PROJECT_ROOT / 'data_processed' / '03_anatomical_ROI'
FILES_TO_PROCESS = _sap_value('FILES_TO_PROCESS')
DAPI_CHANNEL_INDEX = _sap_value('DAPI_CHANNEL_INDEX')
ROI_SIZE_UM = _sap_value('ROI_SIZE_UM')
ROI_HALF_UM = ROI_SIZE_UM / 2.0
ROI_AREA_MM2 = ROI_SIZE_UM * ROI_SIZE_UM / 1000000.0
MOSAIC_GAP_UM = _sap_value('MOSAIC_GAP_UM')
DISPLAY_LOW_PERCENTILE = _sap_value('DISPLAY_LOW_PERCENTILE')
DISPLAY_HIGH_PERCENTILE = _sap_value('DISPLAY_HIGH_PERCENTILE')

def fail(message: str) -> None:
    print(f'\nERROR: {message}\n', file=sys.stderr)
    sys.exit(1)

def infer_condition(filename: str) -> str:
    name = filename.lower()
    if name.startswith('misa-') or 'misa-egfp' in name:
        return 'SNAIL'
    if name.startswith('p4-') or 'p4-egfp' in name:
        return 'SAP_P4'
    return 'UNKNOWN'

def safe_float(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else np.nan
    except Exception:
        return np.nan

def local_tag(tag: str) -> str:
    return tag.split('}')[-1]

def xml_to_string(metadata) -> str:
    if metadata is None:
        return ''
    if isinstance(metadata, bytes):
        return metadata.decode('utf-8', errors='replace')
    return str(metadata)

def parse_scaling_um(metadata_xml: str) -> dict[str, float]:
    out = {'pixel_size_x_um': np.nan, 'pixel_size_y_um': np.nan}
    if not metadata_xml.strip():
        return out
    try:
        root = ET.fromstring(metadata_xml)
    except Exception:
        return out
    mapping = {'X': 'pixel_size_x_um', 'Y': 'pixel_size_y_um'}
    for elem in root.iter():
        if local_tag(elem.tag) != 'Distance':
            continue
        axis_id = elem.attrib.get('Id', '').strip().upper()
        if axis_id not in mapping:
            continue
        for child in elem.iter():
            if local_tag(child.tag) == 'Value' and child.text:
                value_m = safe_float(child.text)
                if np.isfinite(value_m):
                    out[mapping[axis_id]] = value_m * 1000000.0
                break
    return out

def extract_channel_2d(data: np.ndarray, axes: str, channel_index: int) -> np.ndarray:
    if len(axes) != data.ndim:
        raise RuntimeError(f'axes/data mismatch: axes={axes}, shape={data.shape}')
    indexer = []
    kept_axes = []
    for axis_name, size in zip(axes, data.shape):
        if axis_name == 'C':
            if channel_index >= size:
                raise IndexError(f'Requested channel={channel_index}, but C={size}')
            indexer.append(channel_index)
        elif axis_name in ('Y', 'X', 'Z'):
            indexer.append(slice(None))
            kept_axes.append(axis_name)
        else:
            indexer.append(0)
    arr = np.asarray(data[tuple(indexer)])
    if 'Z' in kept_axes:
        z_axis = kept_axes.index('Z')
        arr = np.max(arr, axis=z_axis)
        kept_axes.pop(z_axis)
    if arr.ndim != 2 or set(kept_axes) != {'Y', 'X'}:
        raise RuntimeError(f'Could not reduce to YX. Remaining axes={kept_axes}, shape={arr.shape}')
    if kept_axes == ['X', 'Y']:
        arr = arr.T
    return arr

def read_dapi(path: Path):
    with czifile.CziFile(str(path)) as czi:
        axes = str(czi.axes)
        metadata_xml = xml_to_string(czi.metadata())
        data = np.asarray(czi.asarray())
    scaling = parse_scaling_um(metadata_xml)
    px_x = scaling['pixel_size_x_um']
    px_y = scaling['pixel_size_y_um']
    if not np.isfinite(px_x) or not np.isfinite(px_y):
        raise RuntimeError(f'Could not read XY pixel size from metadata: {path.name}')
    if abs(px_x - px_y) / max(px_x, px_y) > 0.01:
        raise RuntimeError(f'Unexpected anisotropic XY sampling: {px_x} vs {px_y} um/pixel')
    pixel_size_um = float((px_x + px_y) / 2.0)
    dapi = extract_channel_2d(data=data, axes=axes, channel_index=DAPI_CHANNEL_INDEX).astype(np.float32)
    return (dapi, axes, pixel_size_um)

def contrast_limits(img: np.ndarray):
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo = float(np.percentile(finite, DISPLAY_LOW_PERCENTILE))
    hi = float(np.percentile(finite, DISPLAY_HIGH_PERCENTILE))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)

def build_mosaic_layout(image_records: list[dict]) -> list[dict]:
    max_width_um = max((rec['width_um'] for rec in image_records))
    max_height_um = max((rec['height_um'] for rec in image_records))
    cell_width_um = max_width_um + MOSAIC_GAP_UM
    cell_height_um = max_height_um + MOSAIC_GAP_UM
    for idx, rec in enumerate(image_records):
        row = idx // 2
        col = idx % 2
        offset_y_um = row * cell_height_um
        offset_x_um = col * cell_width_um
        rec['mosaic_row'] = row
        rec['mosaic_col'] = col
        rec['offset_y_um'] = offset_y_um
        rec['offset_x_um'] = offset_x_um
        rec['world_y0_um'] = offset_y_um
        rec['world_y1_um'] = offset_y_um + rec['height_um']
        rec['world_x0_um'] = offset_x_um
        rec['world_x1_um'] = offset_x_um + rec['width_um']
    return image_records

def find_image_for_world_point(point_yx: np.ndarray, image_records: list[dict]):
    y, x = map(float, point_yx)
    matches = []
    for rec in image_records:
        if rec['world_y0_um'] <= y <= rec['world_y1_um'] and rec['world_x0_um'] <= x <= rec['world_x1_um']:
            matches.append(rec)
    if len(matches) == 1:
        return matches[0]
    return None

def make_world_box(point_yx: np.ndarray) -> np.ndarray:
    y, x = map(float, point_yx)
    return np.array([[y - ROI_HALF_UM, x - ROI_HALF_UM], [y - ROI_HALF_UM, x + ROI_HALF_UM], [y + ROI_HALF_UM, x + ROI_HALF_UM], [y + ROI_HALF_UM, x - ROI_HALF_UM]], dtype=float)

def point_is_fully_inside_image(point_yx: np.ndarray, rec: dict) -> bool:
    y, x = map(float, point_yx)
    return y - ROI_HALF_UM >= rec['world_y0_um'] and y + ROI_HALF_UM <= rec['world_y1_um'] and (x - ROI_HALF_UM >= rec['world_x0_um']) and (x + ROI_HALF_UM <= rec['world_x1_um'])

def world_rect_from_point(point_yx: np.ndarray, rec: dict, roi_class: str):
    y, x = map(float, point_yx)
    return {'image_name': rec['filename'], 'condition': rec['condition'], 'roi_class': roi_class, 'center_world_y_um': y, 'center_world_x_um': x, 'world_y0_um': y - ROI_HALF_UM, 'world_y1_um': y + ROI_HALF_UM, 'world_x0_um': x - ROI_HALF_UM, 'world_x1_um': x + ROI_HALF_UM}

def rectangles_overlap(a: dict, b: dict) -> bool:
    if a['image_name'] != b['image_name']:
        return False
    return not (a['world_x1_um'] <= b['world_x0_um'] or a['world_x0_um'] >= b['world_x1_um'] or a['world_y1_um'] <= b['world_y0_um'] or (a['world_y0_um'] >= b['world_y1_um']))

def select_all_rois_in_one_viewer(image_records: list[dict]):
    viewer = napari.Viewer(title='Figure 1C | fixed 300 x 300 um ROI selection | DAPI only')
    for rec in image_records:
        viewer.add_image(rec['dapi'], name=f"{rec['condition']} | {rec['filename']}", colormap='gray', contrast_limits=contrast_limits(rec['dapi']), scale=(rec['pixel_size_um'], rec['pixel_size_um']), translate=(rec['offset_y_um'], rec['offset_x_um']))
    cc_layer = viewer.add_points(np.empty((0, 2), dtype=float), name='CC_centers', size=22, face_color='yellow')
    noncc_layer = viewer.add_points(np.empty((0, 2), dtype=float), name='nonCC_centers', size=22, face_color='cyan')
    box_layer = viewer.add_shapes([], name='ROI_boxes', shape_type='rectangle', edge_width=2, edge_color='white', face_color='transparent')
    status_layer = viewer.add_points(np.empty((0, 2), dtype=float), name='INVALID_centers', size=30, face_color='red', visible=True)
    redraw_guard = {'active': False}

    def collect_candidate_rectangles():
        rects = []
        for roi_class, layer in [('CC', cc_layer), ('nonCC', noncc_layer)]:
            for point in np.asarray(layer.data, dtype=float):
                rec = find_image_for_world_point(point, image_records)
                if rec is None:
                    rects.append({'valid': False, 'reason': 'Point is not inside exactly one image.', 'point': point, 'image_rec': None, 'roi_class': roi_class, 'rect': None})
                    continue
                if not point_is_fully_inside_image(point, rec):
                    rects.append({'valid': False, 'reason': '300 um ROI extends outside image.', 'point': point, 'image_rec': rec, 'roi_class': roi_class, 'rect': world_rect_from_point(point, rec, roi_class)})
                    continue
                rects.append({'valid': True, 'reason': '', 'point': point, 'image_rec': rec, 'roi_class': roi_class, 'rect': world_rect_from_point(point, rec, roi_class)})
        for i in range(len(rects)):
            if rects[i]['rect'] is None:
                continue
            for j in range(i + 1, len(rects)):
                if rects[j]['rect'] is None:
                    continue
                if rectangles_overlap(rects[i]['rect'], rects[j]['rect']):
                    rects[i]['valid'] = False
                    rects[j]['valid'] = False
                    rects[i]['reason'] = 'ROI overlaps another ROI.'
                    rects[j]['reason'] = 'ROI overlaps another ROI.'
        return rects

    def redraw_boxes(event=None):
        if redraw_guard['active']:
            return
        redraw_guard['active'] = True
        try:
            candidates = collect_candidate_rectangles()
            boxes = []
            colors = []
            invalid_points = []
            for item in candidates:
                if item['rect'] is None:
                    invalid_points.append(item['point'])
                    continue
                boxes.append(make_world_box(item['point']))
                if item['valid']:
                    if item['roi_class'] == 'CC':
                        colors.append('yellow')
                    else:
                        colors.append('cyan')
                else:
                    colors.append('red')
                    invalid_points.append(item['point'])
            if boxes:
                box_layer.data = boxes
                box_layer.edge_color = colors
                box_layer.face_color = 'transparent'
            else:
                box_layer.data = []
            if invalid_points:
                status_layer.data = np.asarray(invalid_points, dtype=float)
            else:
                status_layer.data = np.empty((0, 2), dtype=float)
        finally:
            redraw_guard['active'] = False
    cc_layer.events.data.connect(redraw_boxes)
    noncc_layer.events.data.connect(redraw_boxes)
    viewer.layers.selection.active = cc_layer
    try:
        cc_layer.mode = 'add'
    except Exception:
        pass
    print()
    print('=' * 80)
    print('Napari ROI selection')
    print('=' * 80)
    print('All six real DAPI images are open in one 3 x 2 canvas.')
    print()
    print('CC:')
    print('  select CC_centers -> Add Points -> click ROI centers')
    print()
    print('nonCC:')
    print('  select nonCC_centers -> Add Points -> click ROI centers')
    print()
    print('Box colors:')
    print('  yellow = valid CC')
    print('  cyan   = valid nonCC')
    print('  red    = invalid (outside image or overlapping)')
    print()
    print('Move/delete point centers normally to adjust ROIs.')
    print('Close napari only after all six images are finished.')
    print()
    print('488/FISH signal is NOT shown.')
    print()
    napari.run()
    final_candidates = collect_candidate_rectangles()
    problems = [item for item in final_candidates if not item['valid']]
    if problems:
        lines = []
        for item in problems:
            rec = item['image_rec']
            image_name = rec['filename'] if rec is not None else 'NO_IMAGE'
            y, x = item['point']
            lines.append(f"{item['roi_class']} | {image_name} | world center=({x:.1f}, {y:.1f}) um | {item['reason']}")
        raise RuntimeError('Invalid ROI(s) remain after closing napari:\n' + '\n'.join((f'  - {line}' for line in lines)) + '\n\nRerun Step 03 and move/delete the red ROI centers.')
    return final_candidates

def candidates_to_roi_table(candidates: list[dict]):
    records = []
    class_counter = {}
    for item in candidates:
        rec = item['image_rec']
        point = item['point']
        roi_class = item['roi_class']
        world_y, world_x = map(float, point)
        local_y_um = world_y - rec['offset_y_um']
        local_x_um = world_x - rec['offset_x_um']
        px = rec['pixel_size_um']
        key = (rec['filename'], roi_class)
        class_counter[key] = class_counter.get(key, 0) + 1
        index = class_counter[key]
        roi_id = f"{Path(rec['filename']).stem}_{roi_class}_{index:02d}"
        records.append({'roi_id': roi_id, 'image_name': rec['filename'], 'condition': rec['condition'], 'roi_class': roi_class, 'roi_index_within_class': index, 'pixel_size_um': px, 'roi_width_um': ROI_SIZE_UM, 'roi_height_um': ROI_SIZE_UM, 'roi_area_mm2': ROI_AREA_MM2, 'center_x_um': local_x_um, 'center_y_um': local_y_um, 'x0_um': local_x_um - ROI_HALF_UM, 'x1_um': local_x_um + ROI_HALF_UM, 'y0_um': local_y_um - ROI_HALF_UM, 'y1_um': local_y_um + ROI_HALF_UM, 'center_x_px': local_x_um / px, 'center_y_px': local_y_um / px, 'x0_px': (local_x_um - ROI_HALF_UM) / px, 'x1_px': (local_x_um + ROI_HALF_UM) / px, 'y0_px': (local_y_um - ROI_HALF_UM) / px, 'y1_px': (local_y_um + ROI_HALF_UM) / px, 'mosaic_center_x_um': world_x, 'mosaic_center_y_um': world_y, 'mosaic_offset_x_um': rec['offset_x_um'], 'mosaic_offset_y_um': rec['offset_y_um']})
    return pd.DataFrame(records)

def main() -> None:
    for filename in FILES_TO_PROCESS:
        path = RAW_DIR / filename
        if not path.exists():
            fail(f'Missing raw CZI:\n{path}')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = OUTPUT_PARENT / timestamp
    out.mkdir(parents=True, exist_ok=False)
    image_records = []
    print('=' * 80)
    print('WT Figure 1C | Step 03 | 3 SNAIL + 3 real SAP(P4) DAPI images')
    print('=' * 80)
    print(f'Fixed ROI: {ROI_SIZE_UM:.0f} x {ROI_SIZE_UM:.0f} um = {ROI_AREA_MM2:.3f} mm^2')
    print()
    try:
        for filename in FILES_TO_PROCESS:
            path = RAW_DIR / filename
            dapi, axes, pixel_size_um = read_dapi(path)
            h, w = dapi.shape
            image_records.append({'filename': filename, 'condition': infer_condition(filename), 'axes': axes, 'pixel_size_um': pixel_size_um, 'height_px': h, 'width_px': w, 'height_um': h * pixel_size_um, 'width_um': w * pixel_size_um, 'dapi': dapi})
            print(f'{filename}: {w} x {h} px | {pixel_size_um:.6f} um/px | {w * pixel_size_um:.1f} x {h * pixel_size_um:.1f} um')
        build_mosaic_layout(image_records)
        layout_rows = []
        for rec in image_records:
            layout_rows.append({'image_name': rec['filename'], 'condition': rec['condition'], 'pixel_size_um': rec['pixel_size_um'], 'width_px': rec['width_px'], 'height_px': rec['height_px'], 'width_um': rec['width_um'], 'height_um': rec['height_um'], 'mosaic_row': rec['mosaic_row'], 'mosaic_col': rec['mosaic_col'], 'offset_x_um': rec['offset_x_um'], 'offset_y_um': rec['offset_y_um']})
        pd.DataFrame(layout_rows).to_csv(out / 'mosaic_layout.csv', index=False, encoding='utf-8-sig')
        candidates = select_all_rois_in_one_viewer(image_records)
        roi_df = candidates_to_roi_table(candidates)
        roi_df.to_csv(out / 'ROI_definitions.csv', index=False, encoding='utf-8-sig')
        if not roi_df.empty:
            roi_count_df = roi_df.groupby(['image_name', 'condition', 'roi_class'], as_index=False).size().rename(columns={'size': 'n_ROIs'})
        else:
            roi_count_df = pd.DataFrame(columns=['image_name', 'condition', 'roi_class', 'n_ROIs'])
        roi_count_df.to_csv(out / 'ROI_count_summary.csv', index=False, encoding='utf-8-sig')
        expected_pairs = []
        for filename in FILES_TO_PROCESS:
            for roi_class in ('CC', 'nonCC'):
                expected_pairs.append((filename, roi_class))
        count_lookup = {(str(row['image_name']), str(row['roi_class'])): int(row['n_ROIs']) for _, row in roi_count_df.iterrows()}
        design_problems = []
        for filename, roi_class in expected_pairs:
            n = count_lookup.get((filename, roi_class), 0)
            if n != 1:
                design_problems.append(f'{filename} | {roi_class}: expected 1 ROI, found {n}')
        if design_problems:
            raise RuntimeError('Formal ROI design requires exactly 1 CC + 1 nonCC ROI per image. Problems:\n  - ' + '\n  - '.join(design_problems))
        run_lines = ['WT Figure 1C | Step 03 anatomical ROI definition', f'timestamp={timestamp}', f'project_root={PROJECT_ROOT}', f'raw_dir={RAW_DIR}', f'files={FILES_TO_PROCESS}', '', 'CHANNEL ORDER:', 'channel 0 = 488 / EGFP-probe background signal', 'channel 1 = DAPI', f'dapi_channel_index={DAPI_CHANNEL_INDEX}', '', f'roi_width_um={ROI_SIZE_UM}', f'roi_height_um={ROI_SIZE_UM}', f'roi_area_mm2={ROI_AREA_MM2}', '', 'Selection software=napari', 'All six real DAPI Lpic images opened simultaneously=yes', 'Display arrangement=3x2 mosaic in physical um coordinates; SNAIL left, SAP(P4) right', '488/FISH spots displayed during ROI selection=no', '', 'ROI classes:', 'CC = corpus callosum', 'nonCC = non-corpus-callosum', '', 'Validation:', 'ROI must remain within its own image=yes', 'ROI overlap within same image allowed=no', 'ROI dimensions fixed in physical units=yes', 'Formal design=exactly 1 CC ROI + 1 nonCC ROI per image', '', 'Next:', 'Step 04 intersects frozen Step02 spot coordinates with ROI_definitions.csv and reports spot count and spots/mm^2.']
        (out / 'run_info.txt').write_text('\n'.join(run_lines), encoding='utf-8')
        print()
        print('=' * 80)
        print('DONE')
        print('=' * 80)
        print('Output:', out)
        print()
        print('Review:')
        print('  ROI_definitions.csv')
        print('  ROI_count_summary.csv')
        print('  mosaic_layout.csv')
    except Exception as exc:
        (out / 'ERROR.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print()
        print('ERROR:', exc)
        print('Full traceback saved to:', out / 'ERROR.txt')
        raise
if __name__ == '__main__':
    main()
