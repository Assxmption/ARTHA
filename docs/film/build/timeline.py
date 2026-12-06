# Single source of truth for the cut: shot boundaries (s) and VO placements.
FPS = 60
W, H = 2560, 1440   # real output raster
SHOTS = [  # (id, start, end, letterboxed)
 ("S01",   0.0,   7.0, True),  ("S02",   7.0,  13.5, True), ("S03",  13.5,  20.5, True),
 ("S04",  20.5,  26.0, True),  ("S05",  26.0,  36.5, True), ("S06",  36.5,  45.0, True),
 ("S07",  45.0,  52.5, True),  ("S08",  52.5,  65.5, True), ("S09",  65.5,  74.5, True),
 ("S10",  74.5,  85.5, True),  ("S11",  85.5,  93.0, True), ("S12",  93.0, 111.0, True),
 ("S13", 111.0, 117.5, True),
 # walkthrough opens to full frame (the real system)
 ("S14", 117.5, 124.5, False), ("S15", 124.5, 132.0, False), ("S16", 132.0, 136.0, False),
 ("S17", 136.0, 149.5, False), ("S18", 149.5, 160.5, False), ("S19", 160.5, 167.5, False),
 ("S20", 167.5, 172.5, False), ("S21", 172.5, 184.0, False), ("S22", 184.0, 191.5, False),
 ("S23", 191.5, 199.0, False),
 ("S24", 199.0, 213.5, True),  ("S25", 213.5, 219.0, True), ("S26", 219.0, 230.5, True),
 ("S27", 230.5, 241.5, True),  ("S28", 241.5, 253.0, True),
]
VO = {  # line -> start time (s)
 "V1": 1.6, "V2": 7.6, "V3": 14.2, "V4": 26.6, "V5": 37.0, "V6": 45.6, "V7": 53.2,
 "V8": 66.0, "V9": 74.9, "V10": 85.9, "V11": 93.4, "V12": 111.4, "V13": 117.9,
 "V14": 124.8, "V15": 136.3, "V16": 149.8, "V17": 160.8, "V18": 167.5, "V19": 172.9,
 "V20": 184.3, "V21": 199.4, "V22": 215.2, "V23": 219.5, "V24": 231.0,
}
DUR = SHOTS[-1][2]
def shot_at(t):
    for s in SHOTS:
        if s[1] <= t < s[2]: return s
    return SHOTS[-1]
