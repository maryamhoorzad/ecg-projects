import json

import numpy as np

ROWS = [['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6']]


def lead_regions(json_path, scale=512 / 1100):
    """Region (x0, x1, y0, y1) per lead in resized-image pixels.
    Grid leads: column of the lead x band around its row. 'II_strip' = bottom 10-s strip."""
    leads = json.load(open(json_path))['leads']
    strip = max(leads, key=lambda l: l['end_sample'] - l['start_sample'])
    grid = {l['lead_name']: l for l in leads if l is not strip}

    def baseline(l):                       # median row (y) of the drawn trace
        return float(np.median([p[0] for p in l['plotted_pixels']]))

    def xrange(l):                         # box corners are [y, x]
        xs = [c[1] for c in l['lead_bounding_box'].values()]
        return min(xs), max(xs)

    row_y = [np.mean([baseline(grid[n]) for n in row]) for row in ROWS] + [baseline(strip)]
    half = (row_y[1] - row_y[0]) / 2
    regions = {}
    for r, row in enumerate(ROWS):
        for n in row:
            x0, x1 = xrange(grid[n])
            regions[n] = (x0, x1, row_y[r] - half, row_y[r] + half)
    x0, x1 = xrange(strip)
    regions['II_strip'] = (x0, x1, row_y[3] - half, row_y[3] + half)
    return {k: tuple(int(round(v * scale)) for v in reg) for k, reg in regions.items()}