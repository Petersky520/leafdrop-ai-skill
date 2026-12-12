"""LeafDrop silhouette measurement, perspective inversion and calibration."""
from math import acos, atan, atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .models import (FIT_METHOD, FIT_METHODS, OBLIQUE_CORRECTED, SIDE_VIEW, TOP_DOWN_FALLBACK,
                     TOUCHES_BOUNDARY, Result, bounded, least_squares)
from .omni_baseline import (find_omni_baseline, frame_band_exclusions, level_image,
                            main_support, surface_edges)

DEMO_PRESETS = {"control_hydrophobic": (108, 2.2), "optimized_wetting": (38, -1.5),
                "tilted_auto_level": (76, 35), "dynamic_spreading": None}


def classify_wetting_grade(angle_deg):
    bounded(angle_deg, 0, 180, "接触角")
    return ("超亲水", "易润湿", "中等润湿", "轻度疏水", "强疏水", "超疏水")[
        np.searchsorted([10, 60, 90, 120, 150], angle_deg, side="right")]


def _target(angle, roll, width, height, noise, blur, seed, asymmetry, fraction, pitch):
    bounded(roll, -180, 180, "滚转角")
    if not (0 < fraction < 1 and width > 0 and height > 0 and seed >= 0
            and 0 <= noise < np.inf and 0 <= blur < np.inf):
        raise ValueError("请检查靶标尺寸、位置、噪声和模糊参数。")
    c, s = cos(radians(roll)), sin(radians(roll))
    if pitch is None:
        angles = np.radians([angle+asymmetry/2, angle-asymmetry/2])
        if not (10 < angle < 170 and np.all((angles > 0) & (angles < pi))):
            raise ValueError("靶标角度须在 10° 和 170° 之间。")
        radii = 1/(1-np.cos(angles))
        span = max(radii * np.where(angles < pi/2, np.sin(angles), 1))
    else:
        bounded(pitch, -32, 32, "俯角")
        if not 2 < angle < 178:
            raise ValueError("斜拍靶标角度须在 2° 和 178° 之间。")
        theta, alpha = radians(angle), radians(abs(pitch))
        depth, ca, sa = cos(theta), cos(alpha), sin(alpha)
        hp = 1-depth*ca if theta >= alpha else sin(theta)*sa
        span = (sin(theta) if angle < 90 else 1)/hp
    drop = min(.42*height, .29*width/span)
    cx, cy = width/2, .71*(height-1)+.5
    if abs(roll) > 18 or fraction != .5:
        normal = min(width/max(abs(s), 1e-12), height/max(abs(c), 1e-12))
        along = (fraction-.5)*min(width/max(abs(c), 1e-12), height/max(abs(s), 1e-12))
        cx, cy = cx-.19*s*normal+c*along, height/2+.19*c*normal+s*along
        clearance = min(cx, width-cx, cy, height-cy)
        margin = min(12, .04*clearance) if fraction == .5 else min(.06*min(width, height), .4*clearance)
        for avail, coeff in ((cx, abs(c)*span+max(0, -s)), (width-cx, abs(c)*span+max(0, s)),
                             (cy, abs(s)*span+max(0, c)), (height-cy, abs(s)*span+max(0, -c))):
            drop = min(drop, (avail-margin)/max(coeff, 1e-12))
        if drop <= 0:
            raise ValueError("液滴无法完整入镜。")
    # Ray tests are confined to a narrow band surrounding the analytic silhouette.
    # Deep interior pixels have identical coverage at all 16 samples.
    y, x = np.ogrid[:height, :width]
    x, y = x+.5-cx, y+.5-cy
    u, up = c*x+s*y, s*x-c*y

    def distance(u, up):
        if pitch is None:
            r = np.where(u < 0, radii[0]*drop, radii[1]*drop)
            return np.hypot(u, up+r-drop)-r
        r = drop/hp
        arc = np.hypot(u, up+r*depth*ca)-r
        if sa == 0:
            return arc
        # For clipped rays use the ellipse's implicit sign. Keep the entire
        # possible transition region in the supersampling pass below.
        foot = np.hypot(u, up/sa)-r*sin(theta)
        return np.where(up*ca < r*depth*sa*sa, foot, arc)

    dist = distance(u, up)
    edge = (abs(up) <= 1) | ((up > 0) & (abs(dist) <= (1 if pitch is None or not sa else 1/sa)))
    gray = np.where((up <= 0) | (dist <= 0), 26, 238).astype(np.uint8)
    uu, vv = u[edge], up[edge]
    dark = np.zeros(len(uu))
    for dx in (-.375, -.125, .125, .375):
        for dy in (-.375, -.125, .125, .375):
            a, b = uu+c*dx+s*dy, vv+s*dx-c*dy
            dark += (b <= 0) | (distance(a, b) <= 0)
    gray[edge] = np.rint(238-212*dark/16)
    im = Image.fromarray(gray).filter(ImageFilter.GaussianBlur(blur))
    if noise:
        noisy = np.asarray(im) + np.random.default_rng(seed).normal(0, noise, gray.shape)
        im = Image.fromarray(np.clip(noisy.round(), 0, 255).astype(np.uint8))
    return im.convert("RGB")


def generate_synthetic_droplet_target(angle_deg, tilt_deg=0, width=640, height=480,
                                      noise_std=1.5, blur_sigma=.8, seed=42, asymmetry_deg=0,
                                      center_x_fraction=.5):
    return _target(angle_deg, tilt_deg, width, height, noise_std, blur_sigma, seed,
                   asymmetry_deg, center_x_fraction, None)


def generate_oblique_droplet_target(angle_deg, pitch_deg, roll_deg=0, width=640, height=480,
                                    noise_std=1.5, blur_sigma=.8, seed=42):
    return _target(angle_deg, roll_deg, width, height, noise_std, blur_sigma, seed, 0, .5, pitch_deg)


def generate_demo_droplet(preset="control_hydrophobic"):
    if preset not in DEMO_PRESETS:
        raise ValueError("未知演示预设。")
    if DEMO_PRESETS[preset]:
        return Result(preset=preset, image=generate_synthetic_droplet_target(*DEMO_PRESETS[preset]))
    times = np.linspace(0, 30, 8).tolist()
    frames = [generate_synthetic_droplet_target(31+65*np.exp(-.102*t), 1.2, seed=42+i)
              for i, t in enumerate(times)]
    return Result(preset=preset, timestamps_s=times, frames=frames)


def _circle(points):
    origin = points.mean(axis=0)
    p = points-origin
    z = np.sum(p*p, axis=1)
    scale = 2*sqrt(z.mean())
    if scale <= 0:
        raise ValueError("液滴边缘退化。")
    matrix = np.column_stack(((z-z.mean())/scale, p))
    a, b, c = np.linalg.eigh(matrix.T @ matrix)[1][:, 0]
    if abs(a) < 1e-10:
        raise ValueError("液滴轮廓近似直线。")
    delta = -.5*scale/a*np.array([b, c])
    return (*map(float, origin+delta), sqrt(delta@delta+z.mean()))


def _ellipse(points, baseline, circle, angle):
    x, y, radius = circle
    xs, ys = ((points-[x, y])/radius).T
    penalty = (.0005 + .025*np.clip((65-angle)/35, 0, 1)**2)*sqrt(len(xs))

    def residual(params):
        cx, cy, r, e, skew = params
        dx, dy = xs-cx, ys-cy
        gx, gy = (1+e)*dx+skew*dy, skew*dx+(1-e)*dy
        return np.r_[(dx*gx+dy*gy-r*r)/np.maximum(2*np.hypot(gx, gy), 1e-8), penalty*e, penalty*skew]

    cx, cy, r, e, skew = least_squares(residual, [0, 0, 1, 0, 0],
                                       [-5, -5, .15, -.69, -.69], [5, 5, 5, .69, .69])
    dy = (baseline-y)/radius-cy
    disc = (skew*dy)**2 - (1+e)*((1-e)*dy**2-r*r)
    if disc <= 0:
        raise ValueError("椭圆与基线没有两个交点，请检查基线。")
    root = sqrt(disc)
    dx = (-skew*dy+np.array([-root, root]))/(1+e)
    return (x+radius*(cx+dx)).tolist(), [degrees(atan2(root, -gy)) for gy in skew*dx+(1-e)*dy]


def _tangent(points, baseline, apex, height, left):
    x, y = points[(points[:, 0] < apex) == left].T
    t = baseline-y
    idx = np.flatnonzero((t >= 1.5) & (t <= min(.4*height, 20)))
    if len(idx) < 6:
        idx = t.argsort()[:6]
    if len(idx) < 3 or np.ptp(t[idx]) < .8:
        raise ValueError("局部切线采样点不足。")
    slope = np.polynomial.polynomial.polyfit(t[idx], x[idx], 2)[1]
    return degrees(atan2(1, slope if left else -slope))


def correct_oblique_contact_angle(apparent_angle_deg, pitch_deg):
    bounded(apparent_angle_deg, 0, 180, "表观角")
    bounded(pitch_deg, -32, 32, "俯角")
    return degrees(acos(np.clip(cos(radians(apparent_angle_deg))/cos(radians(pitch_deg)), -1, 1)))


def fit_projected_footprint(points, baseline, circle, pitch_deg):
    x, y, r0 = circle
    alpha = radians(abs(pitch_deg))
    c, ss = cos(alpha), sin(alpha)**2
    center = (y-baseline)/r0
    depth = center/c
    if not ss or r0*depth*ss/c < .2*(baseline-points[:, 1].min()):
        return degrees(acos(np.clip(center, -1, 1)))
    xs, ups = (points[:, 0]-x)/r0, (baseline-points[:, 1])/r0

    def residual(params):
        shift, radius, d = params
        u, v = (xs-shift)/radius, ups/radius
        b = v + d*c
        foot = (u*u+v*v/ss+d*d-1)/np.maximum(2*np.hypot(u, v/ss), 1e-8)
        arc = (u*u+b*b-1)/np.maximum(2*np.hypot(u, b), 1e-8)
        return radius*np.where(v < d*ss/c, foot, arc)

    params = least_squares(residual, [0, 1, np.clip(depth, 0, c)], [-.35, .4, 0], [.35, 2.5, c])
    return degrees(acos(params[2]*c))


def estimate_oblique_pitch(points, baseline, circle):
    x, y, radius = circle
    up = baseline-points[:, 1]
    height = up.max()
    if height < 35:
        return 0.
    # A shallow cap can leave only a short circular segment. Refine on
    # increasingly high arcs, but require symmetric evidence on both wings.
    for fraction in (.54, .80, .92):
        cap = up >= fraction*height
        if cap.sum() < 20:
            return 0.
        if fraction > .54:
            x, y, radius = _circle(points[cap])
        dx = points[:, 0]-x
        if abs(np.hypot(dx, points[:, 1]-y)-radius)[cap].mean() < .10:
            break
    else:
        return 0.
    center = (y-baseline)/radius
    if not .16 <= center <= .93:
        return 0.
    lower = (up >= 2) & (up <= min(.13*height, .15*radius))
    sides = [lower & (dx < 0), lower & (dx >= 0)]
    if min(side.sum() for side in sides) < 7:
        return 0.

    def errors(deg):
        c, s = cos(radians(deg)), sin(radians(deg))
        v = up/radius
        arc = 1-(v+center)**2
        if deg:
            arc = np.where(v < center*(s/c)**2, 1-(center/c)**2-(v/s)**2, arc)
        diff = abs(abs(dx)-radius*np.sqrt(np.maximum(0, arc)))
        return np.array([diff[side].mean() for side in sides])

    initial = errors(0)
    if initial.min() < .16:
        return 0.
    pitch = min(range(4, 33), key=lambda p: errors(p).sum())
    return float(pitch) if (errors(pitch) < np.minimum(.65, .4*initial)).all() else 0.


def _otsu(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    weights = hist.cumsum()
    sums = (hist*np.arange(256)).cumsum()
    score = (weights*sums[-1]-sums*weights[-1])**2 / np.maximum(1, weights*(weights[-1]-weights))
    if score.max() == 0:
        raise ValueError("图像对比度不足。")
    peaks = np.flatnonzero(score == score.max())
    return int((peaks[0]+peaks[-1])//2)


def _top(image, points, width, height, pitch, method, polarity):
    result = Result(perspective_mode=TOP_DOWN_FALLBACK, estimated_pitch_deg=pitch, method=method,
                    polarity=polarity, theta_avg=None, base_width_px=float(width),
                    drop_height_px=float(height), aspect_ratio=float(height/width),
                    warnings=["顶视仅供铺展尺寸参考，无法获得真实接触角，禁止写回配方表。"])
    result.rotated_image, result.contour_points = image, points
    return result


def _outline(gray, threshold, baseline, surface):
    limit = np.minimum(baseline, surface)
    mask = main_support((gray <= threshold) & (np.arange(len(gray))[:, None] <= limit-.75), False)
    if mask is None:
        raise ValueError("基线上方未找到足够大的液滴。")
    if mask[0].any() or mask[:, [0, -1]].any():
        raise ValueError(TOUCHES_BOUNDARY)
    points = surface_edges(gray, threshold, mask)
    points = points[points[:, 1] <= limit[np.rint(points[:, 0]).astype(int)] - 1.7]
    # Discard internal reflections and long thin tips above a rounded shoulder.
    counts = mask.sum(axis=1)
    rows = np.flatnonzero(counts >= max(5, .09*counts.max()))
    if len(rows) and rows[0] - np.argmax(counts > 0) > 4:
        points = points[points[:, 1] >= rows[0]]
    if len(points) < 10:
        raise ValueError("有效液滴边缘点不足。")
    xx, yy = np.rint(points.T).astype(int)
    left = mask.argmax(axis=1)
    right = mask.shape[1]-1-mask[:, ::-1].argmax(axis=1)
    top = mask.argmax(axis=0)
    return points[(xx <= left[yy]+1) | (xx >= right[yy]-1) | (yy <= top[xx]+1)]


def measure_contact_angle(image, *, roi=None, polarity="backlight_dark_drop", manual_baseline=None,
                          baseline_y_offset=0, baseline_tilt_offset=0, fit_method=FIT_METHOD,
                          camera_pitch_deg=None, allow_top_down_fallback=True):
    if fit_method not in FIT_METHODS or polarity not in ("backlight_dark_drop", "bright_drop"):
        raise ValueError("未知拟合方法或液滴极性。")
    bounded(baseline_y_offset, -30, 30, "基线偏移")
    bounded(baseline_tilt_offset, -10, 10, "倾角偏移")
    pitch = bounded(camera_pitch_deg or 0, -90, 90, "相机俯角")
    if abs(pitch) > 32 and not allow_top_down_fallback:
        raise ValueError("俯角超过 32°，无法测角。")
    if isinstance(image, (str, Path)):
        with Image.open(image) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
    else:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = ImageOps.exif_transpose(image).convert("RGB")
    ox, oy, w, h = roi if roi is not None else (0, 0, *image.size)
    if min(ox, oy) < 0 or min(w, h) < 8 or ox+w > image.width or oy+h > image.height:
        raise ValueError("ROI 须在图像内且宽高至少为 8。")
    image = image.crop((ox, oy, ox+w, oy+h))
    # Pillow L is the ITU-R BT.601 transform.
    gray = image.convert("L")
    if polarity == "bright_drop":
        gray = ImageOps.invert(gray)
    gray = np.asarray(gray.filter(ImageFilter.GaussianBlur(.9)))
    threshold = _otsu(gray)
    if manual_baseline is not None:
        x1, y1, x2, y2 = manual_baseline
        if not (ox <= x1 < ox+w and ox <= x2 < ox+w and oy <= y1 < oy+h and oy <= y2 < oy+h):
            raise ValueError("手动基线端点须在 ROI 内。")
        length = hypot(x2-x1, y2-y1)
        if length < 1:
            raise ValueError("请指定两个不同的基线端点。")
        u, v = (x2-x1)/length, (y2-y1)/length
        if u < 0:
            u, v = -u, -v
        x, y = (x1+x2)/2-ox, (y1+y2)/2-oy
        line = (u, v, u*y-v*x)
        leveled = (*level_image(image, gray, line, u*x+v*y, baseline_y_offset, baseline_tilt_offset),
                   "MANUAL", "手动指定基线")
    else:
        leveled = find_omni_baseline(image, gray, threshold, baseline_y_offset, baseline_tilt_offset)
    if leveled is None:
        mask = main_support(frame_band_exclusions(gray <= threshold), False)
        if mask is None or not allow_top_down_fallback:
            raise ValueError("缺少可信的侧视基线。")
        yy, xx = np.nonzero(mask)
        if xx.min() == 0 or yy.min() == 0 or xx.max() == w-1 or yy.max() == h-1:
            raise ValueError(TOUCHES_BOUNDARY)
        a, b = np.ptp(xx)+1, np.ptp(yy)+1
        minor = 4*sqrt(max(0, np.linalg.eigvalsh(np.cov(xx, yy, bias=True))[0]))
        if min(a, b) < 5 or max(a, b) > 5*min(a, b) or len(xx) < .35*a*b or minor < 3:
            raise ValueError("无可用侧视基线或完整铺展轮廓。")
        return _top(image, surface_edges(gray, threshold, mask), 2*sqrt(len(xx)/pi), minor,
                    pitch, fit_method, polarity)
    rgb, levels, base, surface, tilt, correction, confidence, note = leveled
    points = _outline(levels, threshold, base, surface)
    height = float(base-points[:, 1].min())
    if height < 4:
        raise ValueError("液滴高度不足 4 像素。")
    if abs(pitch) > 32:
        return _top(rgb, points, np.ptp(points[:, 0]), height, pitch, fit_method, polarity)
    circle = _circle(points)
    circle_angle = degrees(acos(np.clip((circle[1]-base)/circle[2], -1, 1)))
    (left, right), (el, er) = _ellipse(points, base, circle, circle_angle)
    width = right-left
    if width < 6:
        raise ValueError("接触线宽度不足 6 像素。")
    hw = 2*degrees(atan(2*height/width))
    apex = points[points[:, 1] <= base-height+.7, 0].mean()
    pl, pr = [_tangent(points, base, apex, height, side) for side in (True, False)]
    l, r = dict(ellipse=(el, er), circle=(circle_angle, circle_angle),
                height_width=(hw, hw), polynomial=(pl, pr))[fit_method]
    warnings = []
    if abs(el+er-pl-pr) > 12:
        warnings.append("椭圆与局部切线法相差超过 6°，请复核接触线和轮廓。")
    upper = points[points[:, 1] <= base-.24*height]
    upper_circle = _circle(upper) if len(upper) >= 20 else circle
    if camera_pitch_deg is None and manual_baseline is None and not (baseline_y_offset or baseline_tilt_offset):
        cap = points[points[:, 1] <= base-.54*height]
        pitch = estimate_oblique_pitch(points, base, _circle(cap) if len(cap) >= 20 else upper_circle)
    mode, apparent = SIDE_VIEW, None
    if abs(pitch) >= 4:
        mode = OBLIQUE_CORRECTED
        apparent = fit_projected_footprint(points, base, upper_circle, pitch)
        l = r = correct_oblique_contact_angle(apparent, pitch)
        warnings.append(f"按俯角 {pitch:.1f}° 校正球冠，表观角 {apparent:.2f}°。")
        if l <= abs(pitch)+1:
            warnings.append("可见圆弧过短，校正角仅作参考。请降低相机俯角后复测。")
    volume = pi*height/6*(3*(width/2)**2+height**2)
    result = Result(theta_left=l, theta_right=r, theta_avg=(l+r)/2, theta_asymmetry=abs(l-r),
                    theta_circle=circle_angle, theta_height_width=hw, theta_ellipse_left=el,
                    theta_ellipse_right=er, theta_ellipse_avg=(el+er)/2, theta_poly_left=pl,
                    theta_poly_right=pr, theta_poly_avg=(pl+pr)/2, baseline_y_px=base,
                    baseline_tilt_deg=tilt, orientation_correction_deg=correction,
                    baseline_method_note=note, baseline_confidence=confidence,
                    left_contact_px=[left, base], right_contact_px=[right, base], drop_height_px=height,
                    base_width_px=width, aspect_ratio=height/width, spreading_factor=width/(6*volume/pi)**(1/3),
                    wetting_grade=classify_wetting_grade((l+r)/2), perspective_mode=mode,
                    estimated_pitch_deg=pitch, apparent_theta_avg=apparent, method=fit_method,
                    polarity=polarity, warnings=warnings)
    result.rotated_image, result.contour_points = rgb, points
    return result


def run_benchmark_calibration(angles=(30, 60, 90, 120, 150), tilts=(0, 3, -3), fit_method=FIT_METHOD):
    records = []
    for angle in angles:
        for tilt in tilts:
            m = measure_contact_angle(generate_synthetic_droplet_target(angle, tilt), fit_method=fit_method)
            error = m.theta_avg-angle
            records.append(dict(angle_deg=angle, tilt_deg=tilt, measured_deg=m.theta_avg,
                                error_deg=error, abs_error_deg=abs(error), baseline_tilt_deg=m.baseline_tilt_deg,
                                theta_circle=m.theta_circle, theta_height_width=m.theta_height_width,
                                theta_poly_avg=m.theta_poly_avg))
    if not records:
        raise ValueError("至少需要一组靶标。")
    errors = np.array([r["abs_error_deg"] for r in records])
    mae, maximum = float(errors.mean()), float(errors.max())
    return Result(records=records, mae_deg=mae, rmse_deg=sqrt(np.mean(errors**2)),
                  max_error_deg=maximum, passed=mae < 1 and maximum < 2, method=fit_method)


def analyze_image_sequence(frames, timestamps_s=None, interval_s=1., **options):
    if not len(frames) or not 0 < interval_s < np.inf:
        raise ValueError("须提供图像和正的时间间隔。")
    times = np.arange(len(frames))*interval_s if timestamps_s is None else np.asarray(timestamps_s, float)
    if times.shape != (len(frames),) or not np.isfinite(times).all() or len(np.unique(times)) != len(times):
        raise ValueError("时间戳须与各帧对应且为不重复的有限值。")
    rows, warnings = [], []
    for index, i in enumerate(times.argsort()):
        m = measure_contact_angle(frames[i], **options)
        rows.append(dict(m, frame_index=index, t_s=float(times[i])))
        warnings.extend(f"第 {index+1} 帧 {msg}" for msg in m.warnings)
    top = any(r["perspective_mode"] == TOP_DOWN_FALLBACK for r in rows)
    result = Result(frames=rows, theta0_deg=None, theta_inf_deg=None, k_decay_s_inv=None,
                    delta_theta_30s=None, delta_theta_30s_source=None, warnings=warnings,
                    theta_avg=None if top else m.theta_avg,
                    perspective_mode=TOP_DOWN_FALLBACK if top else m.perspective_mode)
    result.last = m
    if top:
        return result
    t = np.sort(times)-times.min()
    theta = np.array([r["theta_avg"] for r in rows])
    result["theta0_deg"] = float(theta[0])
    if len(rows) >= 3:
        def residual(p):
            return p[1]+(p[0]-p[1])*np.exp(-p[2]*t/t[-1])-theta

        initial, final, rate = (theta[0], theta[0], 0) if np.ptp(theta) < 1e-7 else least_squares(
            residual, [theta[0], theta[-1], 2], [0, 0, 0], [180, 180, np.inf], 500)
        k = rate/t[-1]
        result.update(theta0_deg=float(initial), theta_inf_deg=float(final), k_decay_s_inv=float(k),
                      delta_theta_30s=float((initial-final)*(1-np.exp(-30*k))),
                      delta_theta_30s_source="指数衰减模型推算")
    if t[-1] >= 30:
        result.update(delta_theta_30s=float(theta[0]-np.interp(30, t, theta)),
                      delta_theta_30s_source="实测30s差值")
    return result


def sample_video(path, sample_fps=2., max_frames=120):
    if not 0 < sample_fps < np.inf or max_frames < 1:
        raise ValueError("采样率和最大帧数须为正。")
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("请安装 opencv-python-headless 或改传图片目录或多图路径。") from exc
    cap = cv2.VideoCapture(str(path))
    frames, times = [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < fps < np.inf:
            raise ValueError("视频无法打开或无有效帧率。")
        index = 0
        while len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if index/fps >= len(frames)/min(fps, sample_fps):
                frames.append(Image.fromarray(bgr[:, :, ::-1]))
                times.append(index/fps)
            index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError("视频未读到有效帧。")
    return frames, times


def render_annotated_image(result):
    m = getattr(result, "last", result)
    im = m.rotated_image.copy()
    draw = ImageDraw.Draw(im)
    width = max(2, round(im.width/400))
    top = m.perspective_mode == TOP_DOWN_FALLBACK
    if not top:
        draw.line((0, m.baseline_y_px, im.width, m.baseline_y_px), "#24ed70", width)
    mid = m.contour_points[:, 0].mean()
    for x, y in m.contour_points:
        draw.ellipse((x-1, y-1, x+1, y+1), "#ff33b5" if x < mid else "#00e5ff")
    if top:
        title = f"[TOP-DOWN REFERENCE]  {m.base_width_px:.1f} x {m.drop_height_px:.1f} px"
    else:
        for (x, y), sign, angle in ((m.left_contact_px, 1, m.theta_left), (m.right_contact_px, -1, m.theta_right)):
            length = min(im.size)*.18
            draw.line((x, y, x+sign*length*cos(radians(angle)), y-length*sin(radians(angle))), "#ffdf16", width)
            draw.ellipse((x-5, y-5, x+5, y+5), "#ffeb12", "#333333")
        title = (f"{m.perspective_mode}   theta_avg {m.theta_avg:.2f}°   L/R {m.theta_left:.1f}/{m.theta_right:.1f}°"
                 f"   tilt {m.baseline_tilt_deg:.1f}°")
    try:
        font = ImageFont.load_default(size=max(9, min(24, int(im.width/42))))
    except TypeError:
        font = ImageFont.load_default()
    draw.rectangle((0, 0, im.width, font.getbbox(title)[3]+14), fill="#102b32")
    draw.text((7, 5), title, fill="white", font=font)
    return im
