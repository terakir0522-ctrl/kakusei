"""Seeded procedural audio for the synthetic-source engine detection experiment."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfilt

RATE = 16000
SECONDS = 4
ENGINE_TO_DRONE_DB = (-18, -12, -6, 0, 6)


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def band_noise(rng, n, low, high):
    sos = butter(2, [low, high], btype='bandpass', fs=RATE, output='sos')
    x = sosfilt(sos, rng.standard_normal(n))
    return x / max(rms(x), 1e-12)


def drift(rng, t, step):
    knots = np.arange(-step, t[-1] + 2*step, step)
    return np.interp(t, knots, rng.normal(size=len(knots)))


def acoustic_path(rng, x, t):
    """Keep filtering linear so the two rendered stems have an exact sum."""
    low = rng.uniform(24, 94)
    high = rng.uniform(2200, 6950)
    y = sosfilt(butter(2, [low, high], btype='bandpass', fs=RATE, output='sos'), x)
    with_echo = y.copy()
    for _ in range(rng.integers(0, 4)):
        shift = int(rng.uniform(.002, .037)*RATE)
        with_echo[shift:] += rng.uniform(-.19, .25)*y[:-shift]
    fade = np.minimum(1, np.minimum(t, t[-1]-t)/.025)
    return with_echo * fade


def engine(rng, t):
    cylinders = int(rng.choice([3, 4, 4, 4, 6, 6, 8]))
    idle = rng.uniform(660, 1280)
    raised = rng.uniform(1280, 3100)
    u = t/max(t[-1], 1/RATE)
    profile = int(rng.integers(4))
    if profile == 0:
        throttle = rng.uniform(.0, .85) + .035*drift(rng, t, .55)
    else:
        paths = [[.03, .05, .70, 1, .40, .08],
                 [.25, .70, .52, .85, .96, .72],
                 [.85, .87, .25, .08, .38, .65]]
        nodes = np.clip(np.array(paths[profile-1]) + rng.normal(0,.085,6), 0, 1)
        throttle = PchipInterpolator(np.linspace(0,1,6), nodes)(u)
    rpm = (idle + (raised-idle)*np.clip(throttle,0,1)) * (1 + .012*drift(rng,t,.067))
    crank = rng.uniform(0,2*np.pi) + 2*np.pi*np.cumsum(rpm/60)/RATE
    firing = crank*cylinders/2
    pipe = rng.uniform(185, 530)
    slope = rng.uniform(.80, 1.38)
    fmean = float(np.mean(rpm))*cylinders/120
    harmonic_count = min(32, int(.43*RATE/(rpm.max()*cylinders/120)))
    profile_gains = rng.lognormal(0,.29,harmonic_count)
    profile_gains[0] *= rng.uniform(.65,1.55)
    if harmonic_count > 1:
        profile_gains[1] *= rng.uniform(.9,2.7)
    loading = np.zeros(len(t))
    for h, gain in enumerate(profile_gains,1):
        resonance = .75 + .70*np.exp(-.5*((h*fmean-pipe)/145)**2)
        loading += gain*resonance*h**(-slope)*np.sin(h*firing + .17*h*np.log1p(h) + rng.normal(0,.24))
    uneven = 1 + rng.uniform(.06,.25)*np.sin(crank/2+.2) + .06*drift(rng,t,.075)
    mechanical = rng.uniform(.10,.4)*np.sin(crank) + .14*np.sin(2*crank+.52)
    turbulence = (rng.uniform(.07,.27)*band_noise(rng,len(t),37,480)
                  + rng.uniform(.014,.13)*band_noise(rng,len(t),440,3600))
    vent = np.clip(.95 + .24*np.cos(firing+.2), .6,1.25)
    texture = (uneven*loading + mechanical + vent*turbulence) * (.72+.42*np.clip(throttle,0,1))
    return acoustic_path(rng, texture, t)


def drone(rng, t):
    blades = int(rng.choice([2,2,2,3]))
    shaft = rng.uniform(51,154)
    if rng.random() < .24:
        shaft *= .82
    shared = 1 + rng.uniform(.012,.10)*drift(rng,t,.69)
    rotor_count = int(rng.choice([4,4,4,6]))
    y = np.zeros(len(t))
    for _ in range(rotor_count):
        freq = shaft*rng.uniform(.95,1.055)*np.clip(shared+.012*drift(rng,t,.09),.64,1.35)
        angle = rng.uniform(0,2*np.pi) + 2*np.pi*np.cumsum(freq)/RATE
        blade = blades*angle
        loading = np.zeros(len(t))
        slope = rng.uniform(.70,1.35)
        cap = min(23,int(.43*RATE/(blades*freq.max())))
        motor_formant = rng.uniform(620,1850)
        for h in range(1,cap+1):
            amplitude = (1+.47*np.exp(-((h*blades*shaft-motor_formant)/500)**2))
            amplitude *= rng.lognormal(0,.16)*np.exp(-h/26)/h**slope
            loading += amplitude*np.sin(h*blade + .15*h*np.log1p(h) + rng.normal(0,.21))
        whine = rng.uniform(.015,.085)*np.sin(14*angle+.45) + .045*np.sin(7*angle)
        swirl = (rng.uniform(.04,.22)*band_noise(rng,len(t),70,600)
                 + rng.uniform(.07,.32)*band_noise(rng,len(t),420,4200))
        y += rng.uniform(.65,1.1)*(loading + rng.uniform(.07,.48)*np.sin(angle+.35)
                                   + whine + swirl*(.85+.24*np.cos(blade)))
    return acoustic_path(rng,y,t)


def make_scene(seed, ratio_db, seconds=SECONDS):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds*RATE))/RATE
    e, d = engine(rng,t), drone(rng,t)
    e *= 10**(ratio_db/20) / rms(e)
    d /= rms(d)
    scale = rng.uniform(.58,.88)/max(np.max(np.abs(e+d)),np.max(np.abs(e)),np.max(np.abs(d)))
    e *= scale
    d *= scale
    mix = d+e
    residual = mix-d
    if np.max(np.abs(residual-e))>1e-12:
        raise ArithmeticError('Source subtraction does not match the rendered engine.')
    return e, d, mix, residual
