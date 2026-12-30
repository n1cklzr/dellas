"""Reference dimensions and centre-line profile for the A80 (metres).

X runs nose -> tail with 0 at the front axle, Y is lateral, Z is up from the road.
"""
WHEELBASE = 2.550
LENGTH = 4.515
WIDTH = 1.811
HEIGHT = 1.275
TRACK_F, TRACK_R = 1.520, 1.525
NOSE_X = -0.925
TAIL_X = NOSE_X + LENGTH            # 3.590
# 235/45ZR17 front, 255/40ZR17 rear
TYRE_F = dict(width=0.235, od=0.6433, rim=17 * 0.0254)
TYRE_R = dict(width=0.255, od=0.6358, rim=17 * 0.0254)

# centre-line silhouette, chin -> over the car -> rear valance
PROFILE = [(-0.80, .165), (-0.895, .235), (-0.925, .42), (-0.905, .535), (-0.85, .605), (-0.74, .665),
           (-0.50, .745), (-0.20, .82), (0.10, .877), (0.42, .925), (0.52, .945), (0.90, 1.095),
           (1.27, 1.222), (1.60, 1.275), (1.90, 1.268), (2.15, 1.243), (2.60, 1.145), (3.05, 1.018),
           (3.33, .94), (3.50, .925), (3.545, .895), (3.562, .78), (3.585, .62), (3.59, .50),
           (3.565, .35), (3.46, .235)]
