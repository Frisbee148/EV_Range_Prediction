"""Generate the 10-slide 15-minute Professor Defense PowerPoint (.pptx) deck.

Uses verified visual assets from `EV_Range_Colab_Verification.ipynb`
(`results/notebook_runs/plots/`) and existing benchmark plots (`results/plots/`),
preserving exact image aspect ratios and embedding the full 15-minute speaker
script into each slide's PowerPoint Speaker Notes pane.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[1]
NB_PLOTS = REPO_ROOT / "results" / "notebook_runs" / "plots"
RES_PLOTS = REPO_ROOT / "results" / "plots"

# Color Palette (Academic Navy / Slate / Cobalt / Emerald / Amber)
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_NAVY_MID = RGBColor(30, 41, 59)    # #1E293B
C_BG = RGBColor(248, 250, 252)       # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)    # #FFFFFF
C_BORDER = RGBColor(203, 213, 225)   # #CBD5E1
C_DIVIDER = RGBColor(226, 232, 240)  # #E2E8F0
C_TEXT = RGBColor(15, 23, 42)        # #0F172A
C_MUTED = RGBColor(71, 85, 105)      # #475569
C_SUBTLE = RGBColor(100, 116, 139)   # #64748B

C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_BLUE_BG = RGBColor(239, 246, 255)  # #EFF6FF
C_SKY = RGBColor(56, 189, 248)       # #38BDF8

C_GREEN = RGBColor(5, 150, 105)      # #059669
C_GREEN_BG = RGBColor(236, 253, 245) # #ECFDF5

C_PURPLE = RGBColor(124, 58, 237)    # #7C3AED
C_PURPLE_BG = RGBColor(245, 243, 255)# #F5F3FF

C_AMBER = RGBColor(217, 119, 6)      # #D97706
C_AMBER_BG = RGBColor(255, 251, 235) # #FFFBEB

C_RED = RGBColor(220, 38, 38)        # #DC2626
C_RED_BG = RGBColor(254, 242, 242)   # #FEF2F2

FONT_MAIN = "Calibri"
FONT_MONO = "Liberation Mono"

SLIDE_W = 13.333
SLIDE_H = 7.500


def ensure_cropped_subpanels() -> None:
    """Create crisp high-DPI sub-panel crops from the 3x3 notebook dashboard if needed."""
    dash_path = NB_PLOTS / "sec6_all_9_experiments_dashboard.png"
    if not dash_path.is_file():
        raise FileNotFoundError(f"Missing dashboard plot: {dash_path}")

    with Image.open(dash_path) as im:
        w, h = im.size
        e5_e6 = NB_PLOTS / "crop_e5_e6.png"
        if not e5_e6.is_file():
            im.crop((1205, 975, w, 1898)).save(e5_e6)

        e8_e9 = NB_PLOTS / "crop_e8_e9.png"
        if not e8_e9.is_file():
            im.crop((1205, 1898, w, h)).save(e8_e9)

        e3_e4 = NB_PLOTS / "crop_e3_e4.png"
        if not e3_e4.is_file():
            e3 = im.crop((2410, 72, w, 975))
            e4 = im.crop((0, 975, 1205, 1898))
            th = max(e3.height, e4.height)
            stitched = Image.new("RGB", (e3.width + e4.width + 20, th), (255, 255, 255))
            stitched.paste(e3, (0, (th - e3.height) // 2))
            stitched.paste(e4, (e3.width + 20, (th - e4.height) // 2))
            stitched.save(e3_e4)


def set_slide_bg(slide, color: RGBColor = C_BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_WHITE,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 1.0,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded and shp.adjustments:
        shp.adjustments[0] = 0.025
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: float = 11.0,
    bold: bool = False,
    color: RGBColor = C_TEXT,
    font_name: str = FONT_MAIN,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
    margin_in: float = 0.04,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_in)
    tf.margin_right = Inches(margin_in)
    tf.margin_top = Inches(margin_in)
    tf.margin_bottom = Inches(margin_in)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_rich_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 10.5,
    space_after_pt: float = 4.5,
    lead_color: RGBColor = C_TEXT,
    body_color: RGBColor = C_MUTED,
    bullet_char: str = "• ",
):
    """Add paragraphs with bold lead-in phrases followed by regular explanatory text."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = 1.12
        if bullet_char:
            rb = p.add_run()
            rb.text = bullet_char
            rb.font.name = FONT_MAIN
            rb.font.size = Pt(font_size)
            rb.font.bold = True
            rb.font.color.rgb = lead_color
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return tb


def add_card_with_header(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    accent_color: RGBColor = C_BLUE,
    bg_color: RGBColor = C_WHITE,
) -> tuple[float, float, float, float]:
    """Draw a clean card with a colored left/top accent and header, returning inner content box."""
    add_rect(slide, left, top, width, height, fill_color=bg_color, border_color=C_BORDER, border_pt=1.0)
    # Top accent strip inside card
    add_rect(slide, left, top, width, 0.06, fill_color=accent_color, border_color=None, rounded=False)
    add_textbox(
        slide,
        left + 0.12,
        top + 0.09,
        width - 0.24,
        0.28,
        text=title,
        font_size=11.5,
        bold=True,
        color=accent_color if bg_color == C_WHITE else C_NAVY,
    )
    return (left + 0.12, top + 0.38, width - 0.24, height - 0.44)


def add_picture_card(
    slide,
    img_path: Path,
    left: float,
    top: float,
    width: float,
    height: float,
    caption: str | None = None,
    pad: float = 0.08,
):
    """Draw a white bordered card and center the image inside while strictly preserving aspect ratio."""
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing image asset: {img_path}")
    add_rect(slide, left, top, width, height, fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0)

    cap_h = 0.24 if caption else 0.0
    box_l = left + pad
    box_t = top + pad
    box_w = width - 2 * pad
    box_h = height - 2 * pad - cap_h

    with Image.open(img_path) as im:
        px_w, px_h = im.size

    aspect = px_w / px_h
    if box_w / box_h > aspect:
        final_h = box_h
        final_w = box_h * aspect
    else:
        final_w = box_w
        final_h = box_w / aspect

    img_l = box_l + (box_w - final_w) / 2.0
    img_t = box_t + (box_h - final_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(img_l), Inches(img_t), width=Inches(final_w))

    if caption:
        add_textbox(
            slide,
            left + 0.10,
            top + height - cap_h - 0.03,
            width - 0.20,
            cap_h,
            text=caption,
            font_size=8.8,
            bold=False,
            color=C_SUBTLE,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
            margin_in=0.01,
        )


def add_standard_chrome(
    slide,
    slide_num: int,
    section_tag: str,
    time_tag: str,
    title: str,
    accent: RGBColor = C_BLUE,
) -> None:
    """Add top accent stripe, section pill, timing pill, title, divider, and footer."""
    set_slide_bg(slide, C_BG)
    add_rect(slide, 0.0, 0.0, SLIDE_W, 0.07, fill_color=C_NAVY, border_color=None, rounded=False)

    # Section tag pill
    pill = add_rect(slide, 0.40, 0.16, 2.85, 0.24, fill_color=C_BLUE_BG, border_color=accent, border_pt=0.8)
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"SLIDE {slide_num:02d}  •  {section_tag.upper()}"
    r.font.name = FONT_MAIN
    r.font.size = Pt(8.5)
    r.font.bold = True
    r.font.color.rgb = accent

    # Timing badge on right
    tpill = add_rect(slide, 11.18, 0.16, 1.75, 0.24, fill_color=C_NAVY, border_color=None)
    ttf = tpill.text_frame
    ttf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ttf.margin_left = ttf.margin_right = ttf.margin_top = ttf.margin_bottom = Inches(0.02)
    tp = ttf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    tr = tp.add_run()
    tr.text = f"TIME  {time_tag}"
    tr.font.name = FONT_MAIN
    tr.font.size = Pt(8.5)
    tr.font.bold = True
    tr.font.color.rgb = C_SKY

    # Main Slide Title
    add_textbox(
        slide,
        0.40,
        0.43,
        12.53,
        0.42,
        text=title,
        font_size=19.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
        margin_in=0.02,
    )

    # Subtle divider line
    add_rect(slide, 0.40, 0.89, 12.53, 0.015, fill_color=C_DIVIDER, border_color=None, rounded=False)

    # Footer
    add_textbox(
        slide,
        0.40,
        7.20,
        9.50,
        0.22,
        text="Physics-Informed LSTM for Multi-Vehicle EV Energy, SOC & Remaining Range Prediction",
        font_size=8.5,
        color=C_SUBTLE,
        margin_in=0.01,
    )
    add_textbox(
        slide,
        11.20,
        7.20,
        1.73,
        0.22,
        text=f"Slide {slide_num} / 10",
        font_size=8.5,
        bold=True,
        color=C_SUBTLE,
        align=PP_ALIGN.RIGHT,
        margin_in=0.01,
    )


def style_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 9.0,
    highlight_rows: set[int] | None = None,
):
    highlight_rows = highlight_rows or set()
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = table_shape.table
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)

    # Header row
    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.05)
        cell.margin_right = Inches(0.05)
        cell.margin_top = Inches(0.03)
        cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Data rows
    for i, row in enumerate(rows):
        is_hl = i in highlight_rows
        bg = C_BLUE_BG if is_hl else (C_WHITE if i % 2 == 0 else RGBColor(241, 245, 249))
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size - 0.2)
            r.font.bold = is_hl or (j == 0)
            r.font.color.rgb = C_BLUE if is_hl else C_TEXT
    return table_shape


def set_notes(slide, script_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = script_text.strip()


# =============================================================================
# SPEAKER SCRIPTS (15 Minutes Total @ ~135 wpm = ~2,020 spoken words)
# =============================================================================
SPEAKER_SCRIPTS: dict[int, str] = {
    1: """[Slide 1 | 00:00 – 01:15 | ~75s]
Good morning, Professor. Today I am presenting our work on multi-vehicle Electric Vehicle energy, State of Charge, and remaining driving range prediction using a Physics-Informed LSTM.

Range anxiety remains a practical barrier in EV adoption because remaining range depends simultaneously on vehicle mass, aerodynamic drag, 3D road grade, regenerative braking, and auxiliary cabin loads. If we train a standard multi-task neural network—which we call Model A—purely to minimize MSE against telemetry labels, it behaves like a student memorizing logs without knowing thermodynamics. As soon as training trips are scarce, BMS battery updates arrive infrequently, or sensors become noisy, Model A's three output heads contradict one another: predicted SOC drop disagrees with predicted battery power draw, or battery charge rises while pulling positive traction power uphill.

Our proposed solution, Model B, keeps the exact same 291,331-parameter LSTM backbone and optimizer budget, but introduces a label-free Physics Referee on de-normalized SI outputs. Across 9 controlled benchmark suites totaling 196 GPU runs over 4 production EVs, this regularizer guarantees zero out-of-bounds predictions and cuts physical conservation errors by up to three-fold under degraded telemetry.""",

    2: """[Slide 2 | 01:15 – 02:45 | ~90s]
A major pitfall in EV machine learning is either relying on flat chassis-dynamometer cycles with zero road grade, or inventing arbitrary vehicle coefficients. To avoid both, we engineered the four-layer data pipeline shown in this diagram.

First, in Layer 1, we selected four production EVs spanning 1,418 to 2,495 kilograms and 18.8 to 72.5 kilowatt-hours. Rather than guessing tire friction or drag, we analytically inverted official U.S. EPA coastdown coefficients A and C into SI rolling resistance C_rr and effective drag area Cd*A.

Second, before trusting our longitudinal physics equations, Layer 2 validated them against real 1 Hz on-road CAN-bus logs from a BMW i3 driven across hilly routes in Munich from Technical University of Munich. Over a 1,009-second drive, our physics engine predicted a final SOC of 81.9% versus the actual measured 81.5%—within 0.4 percentage points—and matched SOC-implied energy within 7.4%. Layer 3 cross-checked flat-road power against Argonne National Lab's D3 dynamometer tests.

Finally, Layer 4 combines our validated physics engine with the 3D Monaco SUMO Traffic (MoST) road network, whose coastal-to-alpine elevation spans -0.1 m to +616.3 m with a 170.9-meter standard deviation—yielding 240 unique 10-minute trips, or 144,000 1-Hz telemetry rows.""",

    3: """[Slide 3 | 02:45 – 04:15 | ~90s]
Here are the two exploratory and verification figures generated directly from Sections 2 and 3 of our verification notebook.

On the left 2-by-2 figure, the top-left panel illustrates a single 600-second BMW i3 highway trip at 1 Hz: blue is speed up to 100 km/h, red shaded regions show traction power draw, and green troughs capture regenerative braking clamped at vehicle limits above the 5 m/s cut-in speed. The top-right boxplots confirm wide target diversity—median remaining range spans from 73 km on the BMW i3 up to 191 km on the Tesla Model X—while the bottom-left bars show mean traction demand nearly doubling from 6.1 kW in urban stops to 11.9 kW on highways.

Crucially, how do we define ground-truth remaining range? As shown in the top-right verification figure, standard backward-looking dashboard estimators—Definition A, which divides remaining energy by a trailing 300-second EMA—drift by 121 km MAE when evaluated on 60-second windows because downhill regen drives net energy near zero. Instead, we formulate Definition B: a cyclic trip-repeat oracle matching EPA/WLTP methodology that tiles the trip's energy and distance increments via prefix sums to locate exact depletion—verified by our Base-0 analytic baseline at 0.0012 km MAE. Finally, all splits are enforced strictly at the whole-trip level—168 train, 36 validation, and 36 test trips—guaranteeing zero sliding-window leakage.""",

    4: """[Slide 4 | 04:15 – 05:45 | ~90s]
To isolate the exact contribution of physics regularization, Models A and B are verified programmatically by an automated parameter-parity assertion to share the exact same 291,331 neural weights, architecture, batch order, and Adam learning-rate schedule. We also evaluate Model B+, which adds range-rate consistency L4, and Model C, which adds causal temporal self-attention.

At every 1-second step in a 60-second window, the network concatenates 7 dynamic motion and weather channels with 9 static vehicle specifications, passes them through a 2-layer 128-unit LSTM, and maps each hidden state through three prediction heads. Inside forward(), frozen training-set scaler buffers immediately de-normalize predictions back into physical SI units—dimensionless SOC, Watts, and meters.

Why de-normalize inside the graph? Because our Physics Referee computes the discrete First-Law energy residual r_t: predicted SOC at t+1 minus predicted SOC at t plus P_hat_t * dt / E_usable, alongside ReLU penalties on [0, 1] bounds and discharge monotonicity. Notice the top-right panel from Section 4 of our notebook: as the linear warmup lambda(t) ramps up, pure-data Model A's red conservation violation climbs above 0.0040, whereas Models B, B+, and C plunge below 0.0009—all without touching a single ground-truth label.""",

    5: """[Slide 5 | 05:45 – 07:15 | ~90s]
Before running any head-to-head ablations, we calibrated the physics penalty weight lambda_max in Experiment E7, sweeping five orders of magnitude from 10^-3 to 10^1 on the validation split. As the dual-axis curve on the left shows, the orange dashed physics residual drops monotonically by 51.7 times as lambda_max increases, confirming that our differentiable SI conservation loss works exactly as intended. Validation Range MAE reaches its minimum at lambda_max = 0.01—158.25 km—where physics guides the representation without overpowering the data-fit gradients, so lambda_max = 0.01 was locked for all subsequent experiments.

Next, Experiment E1 evaluates clean, 100%-complete 1-Hz data across 5 random seeds. Here we report an important, honest scientific finding: on clean synthetic data, Model A and Model B tie statistically on Range MAE—130.7 versus 132.7 km, with a paired difference of -2.01 +/- 9.35 km. Why? Because the clean training labels were generated from exact deterministic physics, so an unconstrained LSTM given 18,312 clean windows can infer those correlations purely from data. Even here, however, Model B improves SOC and Power MAE, cuts energy conservation violations by 46%, and reduces cross-seed residual variance by 4.5 times.""",

    6: """[Slide 6 | 07:15 – 08:45 | ~90s]
Looking beyond scalar averages, Section 5 of our notebook stitches non-overlapping 60-second windows across an entire held-out 600-second BMW i3 highway trip and plots parity across all 3,924 test windows.

Look first at the Battery Power row in both figures: in the rollout, Models A and B track rapid 130-kilowatt highway merges and minus-50-kilowatt regenerative braking transients almost on top of ground truth, producing a razor-sharp y = x parity diagonal with 1.55 kW MAE for Model B.

Second, notice an insightful structural feature in the SOC plots: why does predicted SOC sit in a band around 75% with an ~11.7 percentage-point MAE rather than starting at 59%? Because by strict anti-leakage design, initial battery SOC_0—which varies randomly across trips—is excluded from the 7 kinematic inputs so the LSTM cannot trivially copy yesterday's SOC forward. Consequently, a 60-second motion window cannot know what charge level the driver unplugged at, creating an irreducible offset floor—but it CAN know the rate of battery drain! Look at the bottom panel of the rollout: whenever the car brakes or accelerates sharply, Model A's red conservation residual spikes violently (RMS 0.0044), whereas Model B (0.0020) and Model B+ (0.0017) hug the exact zero-conservation line.""",

    7: """[Slide 7 | 08:45 – 10:30 | ~105s]
The real value of Physics-Informed learning emerges as soon as clean, dense supervision disappears—which we tested across Experiments E2, E3, and E4.

First, Experiment E2—shown in the top three-panel curve—reduces training instances from 168 trips down to just 8 trips (5%), using proportional stratified sampling while keeping all 16 input features intact. Look at the middle and right panels at 5% and 10% data: pure-data Model A's power error balloons to 7.10 kW, whereas Model B slashes power error by 56% down to 3.11 kW and keeps physics residuals 23% to 50% lower across the entire curve—and at 100% proportional allocation, Model B outperforms Model A on Range MAE by 11.4 km (113.5 vs 125.0 km).

Second, Experiment E3 (bottom-left) models realistic CAN-bus reporting where motion sensors run at 1 Hz, but BMS battery SOC updates arrive only once every k seconds. At realistic 10-second updates, Model B beats Model A on every metric, improving Range MAE by 8.23 km. Even more strikingly, under a 5-minute (300-second) BMS blackout, Model A has no supervision between endpoints so its conservation error explodes 3.53 times higher. Because Model B's Physics Referee needs zero labels, it bridges the blind 299 seconds—keeping energy residuals 3.19 times lower and cutting Range variance three-fold.

Third, under Experiment E4 with Gaussian sensor noise and 1% BMS quantization, Model B acts as a natural physics filter, cutting Power MAE by 15.9% and conservation error by 47.3%.""",

    8: """[Slide 8 | 10:30 – 12:00 | ~90s]
Next, in Experiments E5 and E6, we ask whether the network can generalize zero-shot to unseen vehicles and unseen high-speed regimes.

Experiment E5 runs strict 4-Fold Leave-One-Vehicle-Out cross-validation across 40 training runs. Examining the individual vehicle folds in the top-left plot and bottom table reveals a sharp physical boundary between interpolation and extrapolation. When holding out the Ford Focus EV—whose 1,758-kilogram mass and 23-kWh pack lie inside the convex hull of the BMW i3, Chevy Bolt, and Model X—both models generalize remarkably well at 45.0 km Range MAE, with Model B cutting physics residuals by 19.6%. Conversely, when holding out the Tesla Model X—which at 2,495 kg is 737 kg heavier than any car in training—errors jump to 192.9 km and 7.92 kW for both models. This proves an important theoretical boundary: L2 enforces internal consistency between P_hat and SOC_hat, not external Newton force scaling on unseen heavy masses.

Meanwhile, in Experiment E6 (top-right), models trained solely on slow urban and arterial streets were tested on unseen highways where 0.5 * rho * Cd*A * v^2 drag surges—and Model B beat Model A on every single metric while cutting seed variance by 35%.""",

    9: """[Slide 9 | 12:00 – 13:30 | ~90s]
Looking at Experiments E8 and E9 alongside our complete 9-experiment synthesis dashboard, we answer two practical engineering questions: how much driving history does a range predictor actually need, and how sensitive is EV range to tire and motor assumptions?

In Experiment E8 (top-left), expanding Model B's causal lookback window from 30 seconds and 60 seconds up to 120 seconds delivered the largest single range accuracy improvement in the entire benchmark: Range MAE dropped by 14.31 km down to 113.72 km, Range RMSE fell by 52.74 km, Power MAE dropped to 1.14 kW, and Physics Residual RMS fell 4.53-fold to 0.000865. Physically, urban traffic lights in our Monaco network cycle every 40 to 90 seconds; a 30-second window trapped at a red light sees only auxiliary cabin load, whereas a 120-second window captures a full stop-and-cruise cycle to infer true trip energy rate.

Finally, Experiment E9 perturbs rolling resistance C_rr and drivetrain efficiency eta_dt across literature bounds, swinging mean range by -13.3% to +15.8% (137.5 to 183.7 km)—directly justifying our decision to source vehicle-specific road-load targets from EPA coastdown tests.""",

    10: """[Slide 10 | 13:30 – 15:00 | ~90s]
To conclude on Slide 10, this diagnostic from Section 5C highlights two final guarantees. On the left, stratifying test error by battery charge band shows that in the critical 50-to-25% low-SOC zone—where drivers actually risk stranding—Model B reduces Range MAE by 94 km compared to Model A (640 vs. 734 km). On the right, Model C's causal self-attention heatmap shows an exact zero upper triangle, confirming zero future-timestep leakage.

Stepping back across all 196 GPU runs and 23 automated unit tests, three conclusions stand out: first, physics regularization acts as a label-free guardrail—matching pure ML on clean data, while cutting power error by up to 56% under data scarcity and keeping conservation errors 3.2 times lower during 5-minute BMS blackouts, with 0.00% bound violations everywhere. Second, L2 couples power and SOC dynamics, while extending lookback memory to 120 seconds yields the biggest jump in range accuracy.

Openly stating our limitations: training trajectories use IDM kinematics over 3D Monaco roads with constant motor efficiencies and cyclic route-repeat range labels. Our immediate next step is transfer-learning this pre-trained physics-informed backbone directly onto real-world Munich fleet telemetry and integrating look-ahead GPS elevation. Thank you, Professor—I welcome your questions.""",
}


# =============================================================================
# SLIDE BUILDERS (1..10)
# =============================================================================
def build_slide_1(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_BG)

    # Dark Navy Hero Banner
    add_rect(slide, 0.0, 0.0, SLIDE_W, 2.08, fill_color=C_NAVY, border_color=None, rounded=False)
    add_rect(slide, 0.0, 2.08, SLIDE_W, 0.05, fill_color=C_SKY, border_color=None, rounded=False)

    add_textbox(
        slide,
        0.45,
        0.18,
        9.50,
        0.26,
        text="ACADEMIC PROJECT DEFENSE  •  15-MINUTE TECHNICAL PRESENTATION  (TIME: 00:00 – 01:15)",
        font_size=9.5,
        bold=True,
        color=C_SKY,
    )
    add_textbox(
        slide,
        0.45,
        0.48,
        12.40,
        0.95,
        text="Physics-Informed Neural Networks (PINNs) for\nMulti-Vehicle EV Energy, SOC & Remaining Range Prediction",
        font_size=24.0,
        bold=True,
        color=C_WHITE,
    )
    add_textbox(
        slide,
        0.45,
        1.50,
        12.40,
        0.42,
        text="Matched-Budget Sequence-to-Sequence LSTM with Label-Free First-Law Conservation Regularization Across 4 EPA-Certified EVs",
        font_size=12.0,
        color=RGBColor(203, 213, 225),
    )

    # 4 KPI Cards Strip
    kpis = [
        ("4 Production EVs", "1,418–2,495 kg  |  18.8–72.5 kWh\nDerived from U.S. EPA Coastdown", C_BLUE),
        ("144,000 Rows @ 1 Hz", "240 Trips on 3D Monaco Terrain\nElevation -0.1 m to +616.3 m", C_GREEN),
        ("9 Controlled Studies", "196 Tesla T4 GPU Runs (E1–E9)\n23 / 23 Automated Unit Tests Pass", C_PURPLE),
        ("0.00% Bound Violations", "-56% Power Error (Small Data)\n3.2× Tighter Physics (Sparse BMS)", C_AMBER),
    ]
    card_w = 2.98
    gap = 0.204
    for idx, (big, sub, col) in enumerate(kpis):
        x = 0.40 + idx * (card_w + gap)
        add_rect(slide, x, 2.26, card_w, 0.92, fill_color=C_WHITE, border_color=C_BORDER, border_pt=1.0)
        add_rect(slide, x, 2.26, 0.08, 0.92, fill_color=col, border_color=None, rounded=False)
        add_textbox(slide, x + 0.16, 2.32, card_w - 0.22, 0.32, text=big, font_size=13.0, bold=True, color=col)
        add_textbox(slide, x + 0.16, 2.64, card_w - 0.22, 0.50, text=sub, font_size=8.8, color=C_MUTED)

    # Bottom-Left: Problem & Thesis Card
    ix, iy, iw, ih = add_card_with_header(
        slide, 0.40, 3.32, 4.35, 3.76, "Why Pure-Data AI (Model A) Breaks & Our Thesis", accent_color=C_RED
    )
    add_rich_bullets(
        slide,
        ix,
        iy,
        iw,
        2.55,
        [
            ("1. Energy Accounting Drift: ", "Standard MSE heads predict SOC and Power independently, violating ΔSOC = -P_batt·Δt / E_usable."),
            ("2. Out-of-Bounds Extrapolation: ", "Unconstrained networks risk predicting SOC < 0%, SOC > 100%, or negative range."),
            ("3. Directional Contradictions: ", "SOC predicted rising (charging) during uphill traction power draw (P_batt > 0)."),
            ("Model B Thesis (Physics Referee): ", "Identical 291,331-param LSTM graded by a label-free SI conservation loss—active even during BMS sensor blackouts."),
        ],
        font_size=9.6,
        space_after_pt=5.0,
    )
    add_rect(slide, ix + 0.04, iy + 2.66, iw - 0.08, 0.56, fill_color=C_PURPLE_BG, border_color=C_PURPLE, border_pt=0.8)
    add_textbox(
        slide,
        ix + 0.08,
        iy + 2.70,
        iw - 0.16,
        0.48,
        text="L_total  =  L_data (MSE)  +  λ(t) · [ L_consist + L_bounds + L_mono ]",
        font_size=9.2,
        bold=True,
        color=C_PURPLE,
        font_name=FONT_MONO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom-Right: Architecture Diagram
    add_picture_card(
        slide,
        NB_PLOTS / "existing_report_fig2_architecture.png",
        4.92,
        3.32,
        8.01,
        3.76,
        caption="Matched Multi-Task LSTM Backbone (Models A & B) with Label-Free Physics Referee (Model B Only)",
    )

    add_textbox(slide, 11.20, 7.20, 1.73, 0.22, text="Slide 1 / 10", font_size=8.5, bold=True, color=C_SUBTLE, align=PP_ALIGN.RIGHT)
    set_notes(slide, SPEAKER_SCRIPTS[1])


def build_slide_2(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 2, "Data & Fleet Architecture", "01:15 – 02:45",
        "Four-Tier Authoritative Data Pipeline & EPA-Derived EV Fleet", accent=C_GREEN
    )

    # Top Full-Width Pipeline Diagram
    add_picture_card(
        slide,
        NB_PLOTS / "existing_report_fig1_pipeline.png",
        0.40,
        1.00,
        12.53,
        3.55,
        caption="Four-Layer Data Architecture Combining EPA Coastdown Specs, Real Munich CAN Validation, ANL Dyno Checks & 3D Monaco SUMO Terrain",
    )

    # Bottom-Left: 4-Vehicle EPA Table
    headers = ["Production EV Profile", "ETW Mass", "Usable Pack", "EPA Cd·A", "EPA C_rr", "Validation / Benchmark Role"]
    rows = [
        ["BMW i3 60 Ah (2016)", "1,417.5 kg", "18.8 kWh", "0.591 m²", "0.00733", "V1 Light City  •  TUM Munich Real 1 Hz"],
        ["Ford Focus EV (2016)", "1,757.7 kg", "23.0 kWh", "0.689 m²", "0.00595", "V2 Compact  •  ANL D3 + In-Hull E5"],
        ["Chevy Bolt EV (2023)", "1,757.7 kg", "66.0 kWh", "0.782 m²", "0.00787", "V4 High-Capacity  •  ANL D3 Check"],
        ["Tesla Model X 75D", "2,494.8 kg", "72.5 kWh", "0.778 m²", "0.00685", "V3 Heavy SUV (+737 kg Out-of-Hull E5)"],
    ]
    style_table(
        slide,
        0.40,
        4.68,
        7.85,
        2.38,
        headers,
        rows,
        [1.75, 0.95, 0.95, 0.88, 0.82, 2.50],
        font_size=8.8,
        highlight_rows={0},
    )

    # Bottom-Right: EPA Derivation + Real TUM Munich Validation Card
    ix, iy, iw, ih = add_card_with_header(
        slide, 8.42, 4.68, 4.51, 2.38, "EPA Coastdown Mapping & Real-Road Gate", accent_color=C_GREEN
    )
    add_rect(slide, ix, iy, iw, 0.56, fill_color=C_GREEN_BG, border_color=C_GREEN, border_pt=0.7)
    add_textbox(
        slide,
        ix + 0.05,
        iy + 0.03,
        iw - 0.10,
        0.50,
        text="C_rr = A_N / (m_ETW · g)\nCd·A = 2 · C_SI / ρ   (ρ = 1.225 kg/m³)",
        font_size=8.8,
        bold=True,
        color=C_GREEN,
        font_name=FONT_MONO,
    )
    add_rich_bullets(
        slide,
        ix,
        iy + 0.64,
        iw,
        1.25,
        [
            ("Real Munich Road Check (TUM TripA01): ", "1,009 s hilly BMW i3 drive → predicted end SOC 81.9% vs. 81.5% measured (0.4 pp error; 7.4% energy match)."),
            ("3D Monaco Terrain (MoST): ", "Elevation σ_z = 170.9 m; max cross-vehicle trace |r| = 0.331 (240 unique trips)."),
        ],
        font_size=9.1,
        space_after_pt=4.0,
    )
    set_notes(slide, SPEAKER_SCRIPTS[2])


def build_slide_3(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 3, "Physics & Dataset EDA", "02:45 – 04:15",
        "3D Longitudinal Physics, Range Definitions (A vs. B) & Zero-Leakage Splits", accent=C_BLUE
    )

    # Left-Top: Notebook Section 2B 2x2 EDA Plot
    add_picture_card(
        slide,
        NB_PLOTS / "sec2_eda_overview.png",
        0.40,
        1.00,
        6.22,
        4.30,
        caption="Notebook Sec 2B: 1 Hz Highway Profile, 4-EV Range Spread, Regime Power & 168/36/36 Trip Split Audit",
    )

    # Left-Bottom: Longitudinal Vehicle Physics Equations Card
    ix, iy, iw, ih = add_card_with_header(
        slide, 0.40, 5.42, 6.22, 1.66, "SI Longitudinal Force & Battery Equations (E1–E12)", accent_color=C_NAVY
    )
    add_textbox(
        slide,
        ix,
        iy,
        iw,
        ih,
        text=(
            "F_trac   = ½ ρ Cd·A v² + m g C_rr cos(θ) + m g sin(θ) + λ_rot m a\n"
            "P_batt   = P_wheel / η_dt + P_aux(T_amb)          [Drive: P_wheel ≥ 0]\n"
            "P_batt   = max(P_wheel·η_rg, -P_rg,max) + P_aux   [Regen: v ≥ 5 m/s]\n"
            "SOC[t+1] = clip( SOC[t] - P_batt[t]·Δt / E_usable,  0.0, 1.0 )"
        ),
        font_size=8.2,
        bold=True,
        color=C_NAVY_MID,
        font_name=FONT_MONO,
    )

    # Right-Top: Notebook Section 3A Baseline & Bug-Fix Plot
    add_picture_card(
        slide,
        NB_PLOTS / "sec3_baseline_bugfixes.png",
        6.78,
        1.00,
        6.15,
        2.32,
        caption="Notebook Sec 3A: 42/9/9 Per-Vehicle Stratification & Def B (0.0012 km) vs. Def A (121.0 km) vs. Ridge (91.3 km)",
    )

    # Right-Bottom: Definition A vs Definition B + Anti-Leakage Card
    rx, ry, rw, rh = add_card_with_header(
        slide, 6.78, 3.44, 6.15, 3.64, "Range Definition Formulation & Anti-Leakage Safeguards", accent_color=C_BLUE
    )
    add_rich_bullets(
        slide,
        rx,
        ry,
        rw,
        rh,
        [
            ("Definition A — Backward 300 s EMA (range_a_m): ", "Traditional dashboard 'Guess-O-Meter' dividing E_rem by trailing EMA(P_batt/v). Lags on steep grades and diverges during downhill regen (121.0 km window MAE)."),
            ("Definition B — Cyclic Trip-Repeat Oracle (range_b_m, Primary Target): ", "Tiles the 600 s trip's (dE, dx) steps cyclically and applies prefix-sum binary search to find exact distance until 0% SOC—matching EPA/WLTP cycle-repeat methodology (verified to 0.0012 km MAE by Base-0)."),
            ("Whole-Trip 70/15/15 Stratification: ", "168 Train / 36 Val / 36 Test whole trips (42 / 9 / 9 per EV across Urban, Arterial, Highway) → 0 overlapping 60 s windows."),
            ("Train-Only Normalization: ", "Separate StandardScalers fitted strictly on 100,800 training rows (asserted in CI tests) prevent test-distribution leakage."),
        ],
        font_size=9.3,
        space_after_pt=5.5,
    )
    set_notes(slide, SPEAKER_SCRIPTS[3])


def build_slide_4(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 4, "PINN Architecture & Loss", "04:15 – 05:45",
        "Matched Multi-Head LSTM Backbone & Label-Free Physics Referee (L0–L6)", accent=C_PURPLE
    )

    # Left-Top: Matched Backbone Card
    lx, ly, lw, lh = add_card_with_header(
        slide, 0.40, 1.00, 5.35, 2.48, "Matched Neural Architecture (PRD §15)", accent_color=C_BLUE
    )
    add_rich_bullets(
        slide,
        lx,
        ly,
        lw,
        lh,
        [
            ("Inputs (16 Channels @ 1 Hz, T_seq = 60 s): ", "7 dynamic (speed, accel, grade, elev, dist, stop, T_amb) + 9 broadcast static EV parameters."),
            ("Shared Backbone (291,331 Params): ", "Linear(16→128) + ReLU → 2-Layer LSTM(128, dropout=0.1) → 3 MLP heads. Model C adds Causal Self-Attention (357,635 params)."),
            ("In-Graph SI De-Normalization: ", "Frozen train-scaler buffers map normalized heads directly to physical SOC [0,1], Power [W], and Range [m]."),
        ],
        font_size=9.2,
        space_after_pt=4.5,
    )

    # Left-Bottom: Composite Loss Equations Card
    px, py, pw, ph = add_card_with_header(
        slide, 0.40, 3.60, 5.35, 3.48, "Label-Free Physics Referee Equations (L0–L6)", accent_color=C_PURPLE
    )
    add_rect(slide, px, py, pw, 1.18, fill_color=C_PURPLE_BG, border_color=C_PURPLE, border_pt=0.8)
    add_textbox(
        slide,
        px + 0.06,
        py + 0.04,
        pw - 0.12,
        1.10,
        text=(
            "r[t] = SOC_hat[t+1] - (SOC_hat[t] - P_hat[t]·Δt / E_usable)\n"
            "L_consist = w_soc · T² · mean( r[t]² )          [0 Labels Used!]\n"
            "L_bounds  = ReLU(-SOC)² + ReLU(SOC-1)² + ReLU(-Range)²\n"
            "L_mono    = ReLU(SOC[t+1]-SOC[t])² · 1(P_hat[t] > 0)"
        ),
        font_size=8.4,
        bold=True,
        color=C_PURPLE,
        font_name=FONT_MONO,
    )
    add_rich_bullets(
        slide,
        px,
        py + 1.26,
        pw,
        1.70,
        [
            ("Inverse-Variance Data Loss (L0): ", "Balances SOC, Power (W²), and Range (m²) gradients automatically from training target variances."),
            ("Linear Warm-Up Schedule λ(t): ", "Ramps 0 → λ_max over 10 epochs so heads stabilize before enforcing tight dSOC/dt conservation."),
            ("Model B+ Extension (L4): ", "Adds causal EMA implied-range consistency penalty."),
        ],
        font_size=9.0,
        space_after_pt=4.0,
    )

    # Right: Notebook Section 4B Training Dynamics 2x2 Plot + Highlight Strip
    add_picture_card(
        slide,
        NB_PLOTS / "sec4_training_dynamics.png",
        5.92,
        1.00,
        7.01,
        5.15,
        caption="Notebook Sec 4B: Validation Convergence, Conservation Residual Drop Under λ(t), Loss Decomposition & Hard Regime",
    )
    add_rect(slide, 5.92, 6.26, 7.01, 0.82, fill_color=C_BLUE_BG, border_color=C_BLUE, border_pt=0.9)
    add_rich_bullets(
        slide,
        6.04,
        6.31,
        6.78,
        0.72,
        [
            ("Key Training Proof (Top-Right Panel): ", "As λ(t) ramps up, pure-data Model A's conservation violation climbs > 0.0040, whereas Models B, B+, and C plunge below 0.0009 (< 0.0005 for C) with zero ground-truth SOC labels required inside r[t]."),
        ],
        font_size=9.2,
        space_after_pt=0.0,
        lead_color=C_BLUE,
        body_color=C_TEXT,
    )
    set_notes(slide, SPEAKER_SCRIPTS[4])


def build_slide_5(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 5, "Calibration & Clean Baseline", "05:45 – 07:15",
        "Physics Weight Calibration (E7) & Clean Full-Data Baseline (E1)", accent=C_BLUE
    )

    # Top-Left: Existing Plot E7
    add_picture_card(
        slide,
        RES_PLOTS / "E7_lambda_sweep.png",
        0.40,
        1.00,
        6.18,
        3.92,
        caption="Existing Benchmark Plot (E7): Validation Range MAE & Physics Residual RMS Across λ_max ∈ [10⁻³, 10¹]",
    )

    # Top-Right: Existing Plot E1
    add_picture_card(
        slide,
        RES_PLOTS / "E1_comparison_bars.png",
        6.75,
        1.00,
        6.18,
        3.92,
        caption="Existing Benchmark Plot (E1): Clean 100% Full-Data Test Range MAE (Mean ± Std Across n = 5 Seeds)",
    )

    # Bottom-Left: E7 Takeaway Card
    lx, ly, lw, lh = add_card_with_header(
        slide, 0.40, 5.04, 4.95, 2.04, "E7 Takeaway: Locking λ_max = 0.01", accent_color=C_GREEN
    )
    add_rich_bullets(
        slide,
        lx,
        ly,
        lw,
        lh,
        [
            ("Optimal Validation Balance: ", "λ_max = 0.01 achieves lowest Val Range MAE (158.25 ± 3.05 km), lowest MAPE (47.1%), and lowest SOC MAE (10.48 pp)."),
            ("51.7× Monotonic Residual Drop: ", "Pushing λ_max → 10 drives Residual RMS from 0.00367 down to 0.000071, proving differentiable SI conservation."),
        ],
        font_size=9.1,
        space_after_pt=4.0,
    )

    # Bottom-Right: E1 Multi-Seed Table
    headers = ["E1 Model (5 Seeds)", "Range MAE (km)", "SOC MAE (pp)", "Power MAE (kW)", "Residual RMS", "Bound Viol"]
    rows = [
        ["Base-0 (Trip Physics)", "0.00 ± 0.00", "0.00", "0.00", "0.000000", "0.00%"],
        ["Base-1 (Window Ridge)", "91.34 ± 0.00", "11.63", "5.41", "0.000082", "0.00%"],
        ["Model A (Data LSTM)", "130.69 ± 8.45", "12.04 ± 0.33", "1.81 ± 0.44", "0.00353 ± 0.00086", "0.00%"],
        ["Model B (PINN LSTM)", "132.70 ± 14.39", "11.72 ± 0.29", "1.73 ± 0.49", "0.00191 ± 0.00019 (-46%)", "0.00%"],
    ]
    style_table(
        slide,
        5.50,
        5.04,
        7.43,
        2.04,
        headers,
        rows,
        [1.75, 1.28, 1.12, 1.15, 1.43, 0.70],
        font_size=8.6,
        highlight_rows={3},
    )
    set_notes(slide, SPEAKER_SCRIPTS[5])


def build_slide_6(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 6, "Trajectory & Parity Diagnostics", "07:15 – 08:45",
        "Continuous 600 s Highway Rollout & 3,924-Window Parity Calibration", accent=C_BLUE
    )

    # Top-Left: Notebook Section 5A Rollout
    add_picture_card(
        slide,
        NB_PLOTS / "sec5a_test_trip_rollout.png",
        0.40,
        1.00,
        6.22,
        4.62,
        caption="Notebook Sec 5A: Stitched 600 s Held-Out Highway Trip (SOC, P_batt, Range B & Instantaneous Residual r_t)",
    )

    # Top-Right: Notebook Section 5B Parity & Error Histograms
    add_picture_card(
        slide,
        NB_PLOTS / "sec5b_parity_calibration.png",
        6.76,
        1.00,
        6.17,
        4.62,
        caption="Notebook Sec 5B: Parity Scatter & Error Density Across All 3,924 Held-Out Test Windows",
    )

    # Bottom Full-Width Dual Insight Card
    ix, iy, iw, ih = add_card_with_header(
        slide, 0.40, 5.74, 12.53, 1.34, "Physical & Architectural Interpretation of Section 5 Diagnostics", accent_color=C_NAVY
    )
    add_rich_bullets(
        slide,
        ix,
        iy,
        iw,
        ih,
        [
            ("Razor-Sharp Power Parity & >55% Smoother Conservation: ", "Both models track 130 kW highway merges and -50 kW regen spikes along y = x (Power MAE = 1.55 kW for Model B), while Model B/B+ suppresses Model A's sharp transition residual spikes (RMS 0.0020 / 0.0017 vs. 0.0044)."),
            ("Why SOC Shows an ~11.7 pp Band (Intentional Anti-Leakage Design): ", "Initial trip SOC_0 is deliberately excluded from the 7 kinematic inputs to block trivial autoregressive SOC copy-through. A 60 s motion window cannot observe unplugging SOC—creating an irreducible offset floor—while Model B tightly locks the drain slope dSOC/dt!"),
        ],
        font_size=9.1,
        space_after_pt=3.5,
    )
    set_notes(slide, SPEAKER_SCRIPTS[6])


def build_slide_7(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 7, "Degraded Telemetry (E2–E4)", "08:45 – 10:30",
        "Where Physics Wins Decisively: Data Scarcity (E2), Sparse BMS (E3) & Noise (E4)", accent=C_GREEN
    )

    # Top Full-Width Existing Plot E2
    add_picture_card(
        slide,
        RES_PLOTS / "E2_data_ablation.png",
        0.40,
        1.00,
        12.53,
        3.35,
        caption="Existing Benchmark Plot (E2): Instance Ablation From 5% (8 Trips) to 100% (168 Trips) — All 16 Input Features Retained",
    )

    # Bottom-Left: Cropped Notebook Sub-Panels E3 & E4
    add_picture_card(
        slide,
        NB_PLOTS / "crop_e3_e4.png",
        0.40,
        4.48,
        6.45,
        2.60,
        caption="Notebook Sec 6B Panels: E3 Sparse BMS Supervision (k=1..300s) & E4 Sensor Noise + 1% BMS Rounding",
    )

    # Bottom-Right: Quantitative Summary Card for E2, E3, E4
    rx, ry, rw, rh = add_card_with_header(
        slide, 7.00, 4.48, 5.93, 2.60, "Quantitative Wins Under Imperfect Real-World Telemetry", accent_color=C_GREEN
    )
    add_rich_bullets(
        slide,
        rx,
        ry,
        rw,
        rh,
        [
            ("E2 Small-Data Scarcity (5% = 8 Trips, 50 Runs): ", "Model B cuts Power MAE by 56% (3.11 vs. 7.10 kW) and Residual RMS by 41%; at 100% proportional trips, beats A on Range MAE (-9%, 113.5 vs. 125.0 km)."),
            ("E3 Sparse BMS Labels (k = 10 s & 300 s Blackout): ", "At k = 10 s, Model B wins EVERY metric (-8.23 km Range MAE, -53% residual). At k = 300 s (5-min gap), Model A residual blows up 3.53× while label-free Model B stays 3.19× lower with 3× tighter Range std (±4.9 vs. ±14.5 km)."),
            ("E4 Noisy Sensors + 1% Quantization: ", "Natural physics filter—cuts Power MAE by 15.9% (1.59 vs. 1.89 kW) and energy mismatch by 47.3%."),
        ],
        font_size=8.9,
        space_after_pt=4.0,
    )
    set_notes(slide, SPEAKER_SCRIPTS[7])


def build_slide_8(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 8, "OOD Generalization (E5 & E6)", "10:30 – 12:00",
        "Zero-Shot Generalization: Unseen Car Models (E5) & Unseen Highways (E6)", accent=C_AMBER
    )

    # Top Zoomed Notebook Panels E5 & E6
    add_picture_card(
        slide,
        NB_PLOTS / "crop_e5_e6.png",
        0.40,
        1.00,
        12.53,
        3.58,
        caption="Notebook Sec 6B Zoomed Panels: E5 4-Fold Leave-One-Vehicle-Out CV (Left) & E6 Urban+Arterial → Highway Extrapolation (Right)",
    )

    # Bottom-Left: E5 Per-Vehicle Fold Table
    headers = ["Held-Out Unseen EV (E5)", "Vehicle Regime", "Model A Range MAE", "Model B Range MAE", "Model B Power / Resid Effect"]
    rows = [
        ["Ford Focus EV (1,758 kg)", "In-Hull Compact", "45.01 ± 3.42 km", "45.06 ± 3.58 km", "3.12 kW  •  -19.6% Residual"],
        ["BMW i3 60 Ah (1,418 kg)", "Light Boundary", "100.49 ± 5.20 km", "102.39 ± 6.07 km", "2.80 kW (-4.8%)  •  -7.3% Resid"],
        ["Chevy Bolt EV (66 kWh)", "High-Pack Boundary", "145.92 ± 10.25 km", "150.97 ± 9.80 km", "3.17 kW (-7.0%)  •  -10.6% Resid"],
        ["Tesla Model X (2,495 kg)", "+737 kg Out-of-Hull", "192.93 ± 31.93 km", "192.93 ± 31.93 km", "7.92 kW (Unseen Mass Limit)"],
    ]
    style_table(
        slide,
        0.40,
        4.72,
        7.35,
        2.34,
        headers,
        rows,
        [1.75, 1.25, 1.35, 1.35, 1.65],
        font_size=8.6,
        highlight_rows={0},
    )

    # Bottom-Right: Physical Boundary Insight + E6 Highway Card
    rx, ry, rw, rh = add_card_with_header(
        slide, 7.90, 4.72, 5.03, 2.34, "Interpolation vs. Extrapolation Physics Insight", accent_color=C_AMBER
    )
    add_rich_bullets(
        slide,
        rx,
        ry,
        rw,
        rh,
        [
            ("In-Hull Success vs. Heavy-SUV Boundary (E5): ", "Focus EV generalizes to 45 km MAE! Holding out 2,495 kg Model X exposes an honest theoretical limit: L2 couples internal P_hat ↔ dSOC/dt, not external F = m·a traction scaling on unseen heavy mass."),
            ("Unseen Highway Extrapolation (E6): ", "Trained only on Urban+Arterial (≤79 km/h) and tested on Highway (>79 km/h, quadratic v² drag): Model B beats Model A on EVERY metric (117.3 vs. 119.1 km MAE, -35% seed std)."),
        ],
        font_size=8.9,
        space_after_pt=4.5,
    )
    set_notes(slide, SPEAKER_SCRIPTS[8])


def build_slide_9(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 9, "Horizon, Sensitivity & Synthesis", "12:00 – 13:30",
        "Temporal Memory Horizon (E8), Parameter Sensitivity (E9) & 196-Run Synthesis", accent=C_BLUE
    )

    # Left-Top: Zoomed E8 + E9 Crop
    add_picture_card(
        slide,
        NB_PLOTS / "crop_e8_e9.png",
        0.40,
        1.00,
        6.30,
        2.68,
        caption="Notebook Sec 6B Zoomed Panels: E8 Sequence Window Sweep & E9 Parameter Sensitivity",
    )

    # Left-Middle: E8 Takeaway Card
    lx, ly, lw, lh = add_card_with_header(
        slide, 0.40, 3.80, 6.30, 1.58, "E8 Sequence Sweep (30 s → 60 s → 120 s): Biggest Range Gain", accent_color=C_BLUE
    )
    add_rich_bullets(
        slide,
        lx,
        ly,
        lw,
        lh,
        [
            ("120 s Window Breakthrough: ", "Range MAE drops -14.31 km (128.03 → 113.72 km), RMSE drops -52.74 km, Power MAE hits 1.14 kW, and Residual RMS drops 4.53× (0.000865)."),
            ("Physical Mechanism: ", "Spans complete 40–90 s urban traffic-light cycles, averaging out stop-idle transients."),
        ],
        font_size=8.9,
        space_after_pt=3.0,
    )

    # Left-Bottom: E9 Takeaway Card
    ex, ey, ew, eh = add_card_with_header(
        slide, 0.40, 5.50, 6.30, 1.58, "E9 Tire & Motor Sensitivity (C_rr ∈ [0.008, 0.012], η_dt ∈ [0.85, 0.93])", accent_color=C_GREEN
    )
    add_rich_bullets(
        slide,
        ex,
        ey,
        ew,
        eh,
        [
            ("-13.3% to +15.8% Range Swing: ", "Mean range shifts from 137.5 km (High Loss) to 183.7 km (Low Loss) around 158.7 km nominal."),
            ("Engineering Justification: ", "Proves why deriving vehicle-specific C_rr and Cd·A from EPA coastdown tests was critical."),
        ],
        font_size=8.9,
        space_after_pt=3.0,
    )

    # Right: Full 3x3 All-9-Experiments Dashboard
    add_picture_card(
        slide,
        NB_PLOTS / "sec6_all_9_experiments_dashboard.png",
        6.86,
        1.00,
        6.07,
        5.12,
        caption="Notebook Sec 6B Master 3×3 Dashboard: Complete Multi-Seed Benchmark Suite (E1–E9, 196 GPU Runs)",
    )
    add_rect(slide, 6.86, 6.24, 6.07, 0.84, fill_color=C_NAVY, border_color=None)
    add_textbox(
        slide,
        7.00,
        6.30,
        5.80,
        0.72,
        text=(
            "Reproducibility & Statistical Rigor Across All 196 GPU Runs:\n"
            "• Offline World Seed (42) frozen separately from Online Training Seeds (0..4)\n"
            "• Every run logged with SHA-256 dataset/config hashes & train-only ScalerBundles"
        ),
        font_size=8.8,
        bold=False,
        color=C_WHITE,
    )
    set_notes(slide, SPEAKER_SCRIPTS[9])


def build_slide_10(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_standard_chrome(
        slide, 10, "Conclusions & Future Work", "13:30 – 15:00",
        "Low-SOC Safety, Causal Interpretability, Conclusions & Honest Limitations", accent=C_PURPLE
    )

    # Top Full-Width Notebook Section 5C Plot
    add_picture_card(
        slide,
        NB_PLOTS / "sec5c_soc_bands_attention.png",
        0.40,
        1.00,
        12.53,
        3.28,
        caption="Notebook Sec 5C: SOC-Band Stratified Range Error (-94 km in Critical 50–25% Band) & Model C Causal Self-Attention (Upper Triangle = 0)",
    )

    # Bottom 3-Column Cards
    col_w = 4.04
    gap = 0.205

    # Col 1: Core Takeaways
    c1x, c1y, c1w, c1h = add_card_with_header(
        slide, 0.40, 4.42, col_w, 2.66, "1. Headline Scientific Takeaways", accent_color=C_GREEN
    )
    add_rich_bullets(
        slide,
        c1x,
        c1y,
        c1w,
        c1h,
        [
            ("Guardrail Under Degradation: ", "Ties pure ML on clean logs (E1), but slashes Power error 56% on 5% data (E2) & cuts 5-min BMS blackout residuals 3.2× (E3)."),
            ("Low-SOC Safety Gain: ", "-94 km Range MAE in critical 50–25% SOC zone; 0.00% bound violations across all 196 runs."),
            ("Coupling vs. Horizon: ", "L2 locks P_hat ↔ dSOC/dt; 120 s memory (E8) unlocks Range (-14.3 km)."),
        ],
        font_size=8.8,
        space_after_pt=3.5,
    )

    # Col 2: Honest Limitations
    c2x, c2y, c2w, c2h = add_card_with_header(
        slide, 0.40 + col_w + gap, 4.42, col_w, 2.66, "2. Honest Project Limitations", accent_color=C_AMBER
    )
    add_rich_bullets(
        slide,
        c2x,
        c2y,
        c2w,
        c2h,
        [
            ("Simulated Kinematics: ", "IDM car-following on 3D Monaco roads rather than fleet CAN logs (though physics verified to 0.4 pp SOC on Munich i3)."),
            ("Shared Conservation Law: ", "Labels and L2 share longitudinal equations; real aging/weather adds unmodeled drift."),
            ("Constant Efficiencies & Cyclic Range: ", "Fixed η_dt/η_rg (no torque-temp maps); Def B repeats current loop rather than GPS route lookahead."),
        ],
        font_size=8.8,
        space_after_pt=3.5,
    )

    # Col 3: Verification & Next Steps
    c3x, c3y, c3w, c3h = add_card_with_header(
        slide, 0.40 + 2 * (col_w + gap), 4.42, col_w, 2.66, "3. Verification & Future Work", accent_color=C_BLUE
    )
    add_rich_bullets(
        slide,
        c3x,
        c3y,
        c3w,
        c3h,
        [
            ("Verified Deliverables: ", "4 EPA EV configs, 144k-row 3D dataset, 23/23 passing pytest invariants, 196 GPU checkpoints & Colab verification suite."),
            ("Transfer Learning to Real Fleets: ", "Fine-tune pre-trained Model B backbone on TUM Munich & real CAN-bus fleet telemetry."),
            ("Force-Level & Route-Aware PINN: ", "Add F_trac residual for heavy-mass extrapolation (E5) + upcoming GPS elevation horizon."),
        ],
        font_size=8.8,
        space_after_pt=3.5,
    )
    set_notes(slide, SPEAKER_SCRIPTS[10])


def generate_presentation(out_path: Path) -> Path:
    ensure_cropped_subpanels()
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)
    build_slide_6(prs)
    build_slide_7(prs)
    build_slide_8(prs)
    build_slide_9(prs)
    build_slide_10(prs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def main() -> None:
    root_pptx = REPO_ROOT / "EV_Range_Comprehensive_10Slide_Defense.pptx"
    docs_pptx = REPO_ROOT / "docs" / "EV_Range_Comprehensive_10Slide_Defense.pptx"
    generate_presentation(root_pptx)
    shutil.copy2(root_pptx, docs_pptx)
    print(f"Generated {root_pptx} ({root_pptx.stat().st_size:,} bytes)")
    print(f"Copied to {docs_pptx}")


if __name__ == "__main__":
    main()
