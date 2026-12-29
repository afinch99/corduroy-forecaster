#!/usr/bin/env python3
"""
Corduroy v5 Executive Forecast Dossier PDF Generator & Email Notifier.
Zero extra LLM API calls ($0.00): deterministically renders the forecast, probability/PCHIP charts,
Question Contract, FRED/Yahoo/Market evidence, and full All-Neon council reasoning into a clean PDF
and styled HTML email, delivered via Resend API (RESEND_API_KEY) or Gmail SMTP (SMTP_USER/SMTP_PASS).
"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import re
import smtplib
import urllib.request
from datetime import datetime, timezone
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0F172A")
INDIGO = colors.HexColor("#4F46E5")
EMERALD = colors.HexColor("#059669")
AMBER_BG = colors.HexColor("#FFFBEB")
AMBER_BORDER = colors.HexColor("#F59E0B")
SLATE_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#E2E8F0")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#64748B")


def _esc(text: str) -> str:
    return html.escape(str(text or ""), quote=False)


def _headline_prediction(res: dict) -> str:
    qtype = res.get("type")
    if qtype == "binary":
        return f"{float(res['probability']) * 100:.1f}% YES"
    if qtype == "multiple_choice":
        probs = res.get("probabilities") or {}
        if not probs:
            return "Multiple Choice"
        top_k = max(probs, key=lambda k: probs[k])
        return f"{top_k}: {probs[top_k] * 100:.1f}%"
    pcts = res.get("percentiles") or {}
    if 50 in pcts:
        return f"Median {float(pcts[50]):.2f}"
    return "Numeric Distribution"


def _render_chart_png(res: dict) -> bytes | None:
    """Render a crisp 220-DPI matplotlib chart (binary gauge, MC bar chart, or PCHIP PDF curve)."""
    qtype = res.get("type")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})

    if qtype == "binary":
        p = float(res["probability"])
        passes = res.get("passes") or []
        fig, ax = plt.subplots(figsize=(6.8, 1.55), dpi=220)
        ax.barh([0], [100], height=0.34, color="#E2E8F0", edgecolor="none")
        ax.barh([0], [p * 100], height=0.34, color="#4F46E5", edgecolor="none", alpha=0.88)
        for idx, ps in enumerate(passes):
            sp = float(ps["probability"]) * 100
            ax.scatter([sp], [0.27], color="#64748B", s=34, zorder=4, marker="v")
        ax.axvline(p * 100, color="#059669", linewidth=2.4, zorder=5)
        ax.text(
            min(96, max(4, p * 100)),
            -0.33,
            f"Final: {p*100:.1f}%",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="#059669",
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, 0.50)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color="#475569")
        ax.set_title("Calibrated Binary Forecast (triangles = individual council seats)", fontsize=8.5, color="#475569", pad=6)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=220, facecolor="white")
        plt.close(fig)
        return buf.getvalue()

    if qtype == "multiple_choice":
        probs = res.get("probabilities") or {}
        if not probs:
            return None
        items = sorted(probs.items(), key=lambda kv: kv[1])
        labels = [k[:36] + ("..." if len(k) > 36 else "") for k, _ in items]
        vals = [v * 100 for _, v in items]
        fig, ax = plt.subplots(figsize=(6.8, max(1.8, 0.42 * len(items) + 0.6)), dpi=220)
        bars = ax.barh(labels, vals, color="#4F46E5", height=0.58, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color="#0F172A")
        ax.set_xlim(0, max(100, max(vals) + 14))
        ax.tick_params(axis="both", labelsize=8.5, colors="#334155")
        ax.set_xlabel("Probability (%)", fontsize=8.5, color="#475569")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=220, facecolor="white")
        plt.close(fig)
        return buf.getvalue()

    # Numeric / Discrete PCHIP PDF chart derived directly from exact CDF
    cdf = res.get("cdf") or []
    xs = res.get("grid_xs") or []
    if len(cdf) < 3 or len(xs) != len(cdf):
        return None
    mids = [(xs[i] + xs[i + 1]) / 2.0 for i in range(len(xs) - 1)]
    pdf = [max(0.0, (cdf[i + 1] - cdf[i]) / max(1e-9, xs[i + 1] - xs[i])) for i in range(len(xs) - 1)]
    pcts = res.get("percentiles") or {}

    fig, ax = plt.subplots(figsize=(6.8, 2.35), dpi=220)
    ax.plot(mids, pdf, color="#4F46E5", linewidth=2.1)
    ax.fill_between(mids, 0, pdf, color="#6366F1", alpha=0.14)

    # Shade central P20-P80 (or P25-P75) core
    lo_k = 20 if 20 in pcts else (25 if 25 in pcts else None)
    hi_k = 80 if 80 in pcts else (75 if 75 in pcts else None)
    if lo_k and hi_k:
        lo_v, hi_v = float(pcts[lo_k]), float(pcts[hi_k])
        mask_x = [x for x in mids if lo_v <= x <= hi_v]
        mask_y = [y for x, y in zip(mids, pdf) if lo_v <= x <= hi_v]
        if mask_x:
            ax.fill_between(mask_x, 0, mask_y, color="#4F46E5", alpha=0.25, label=f"Core [P{lo_k}, P{hi_k}]")

    if 50 in pcts and xs[0] <= float(pcts[50]) <= xs[-1]:
        ax.axvline(float(pcts[50]), color="#059669", linestyle="--", linewidth=1.8, label=f"Median ({float(pcts[50]):.2f})")

    tail_bits = []
    if res.get("p_below_min") is not None:
        tail_bits.append(f"P(<{xs[0]:.2f}) = {float(res['p_below_min'])*100:.1f}%")
    if res.get("p_above_max") is not None:
        tail_bits.append(f"P(>{xs[-1]:.2f}) = {float(res['p_above_max'])*100:.1f}%")
    subtitle = "  |  ".join(tail_bits) if tail_bits else "Bounded Range"
    ax.set_title(f"PCHIP Probability Density over [{xs[0]:.2f}, {xs[-1]:.2f}]   ({subtitle})", fontsize=8.8, color="#334155", pad=7)
    ax.set_ylabel("Density", fontsize=8.5, color="#475569")
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8.5, colors="#334155")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def generate_forecast_pdf(
    question: dict,
    evidence: dict,
    res: dict,
    stage: str = "initial",
    output_path: str | Path | None = None,
) -> bytes:
    """Render a clean executive PDF dossier for a single forecast. Returns PDF bytes (and optionally writes to disk)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.45 * inch,
        bottomMargin=0.45 * inch,
        title=f"Corduroy Forecast — {question.get('title', '')[:60]}",
    )
    styles = getSampleStyleSheet()
    s_eyebrow = ParagraphStyle("Eyebrow", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, textColor=colors.HexColor("#A5B4FC"), leading=10)
    s_hero_title = ParagraphStyle("HeroTitle", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13, textColor=colors.white, leading=17)
    s_hero_meta = ParagraphStyle("HeroMeta", parent=styles["Normal"], fontName="Helvetica", fontSize=8, textColor=colors.HexColor("#CBD5E1"), leading=11)
    s_sec = ParagraphStyle("Sec", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=INDIGO, spaceBefore=10, spaceAfter=4, leading=11)
    s_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9, textColor=TEXT_DARK, leading=12.5)
    s_small = ParagraphStyle("Small", parent=styles["Normal"], fontName="Helvetica", fontSize=8, textColor=TEXT_MUTED, leading=11)
    s_big_pred = ParagraphStyle("BigPred", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=18, textColor=EMERALD, leading=22)

    story = []
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    t_slug = question.get("tournament") or "FutureEval"
    headline = _headline_prediction(res)

    # 1. Hero Header Banner
    hero_cells = [
        [Paragraph(f"CORDUROY v5 · METACULUS FORECAST DOSSIER · {_esc(t_slug.upper())} · STAGE: {_esc(stage.upper())}", s_eyebrow)],
        [Paragraph(_esc(question.get("title", "Untitled Question")), s_hero_title)],
        [Paragraph(
            f"<b>Question #{_esc(question.get('question_id'))}</b>  |  Type: <b>{_esc(str(question.get('type','')).upper())}</b>  |  "
            f"Close: {_esc(str(question.get('scheduled_close_time') or 'N/A')[:16])} UTC  |  "
            f"Generated: {now_str}",
            s_hero_meta,
        )],
    ]
    hero_tbl = Table(hero_cells, colWidths=[7.4 * inch])
    hero_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (0, 0), 11),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 11),
        ("TOPPADDING", (0, 1), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -2), 2),
        ("LINEBELOW", (0, -1), (-1, -1), 3, INDIGO),
    ]))
    story.append(hero_tbl)
    story.append(Spacer(1, 10))

    # 2. Headline Prediction Summary Strip
    q_url = question.get("url") or f"https://www.metaculus.com/questions/{question.get('post_id')}/"
    sub_detail = ""
    if res.get("type") == "binary":
        sub_detail = f"Horizon calibration: {res.get('shrink', 0.93):.2f}x  ·  Bounds clipped to [2%, 98%]"
    elif res.get("type") in ("numeric", "discrete"):
        pcts = res.get("percentiles") or {}
        sub_detail = (
            f"P05={pcts.get(5, pcts.get(10, 0)):.2f}  ·  P20={pcts.get(20, pcts.get(25, 0)):.2f}  ·  "
            f"P80={pcts.get(80, pcts.get(75, 0)):.2f}  ·  P95={pcts.get(95, pcts.get(90, 0)):.2f}"
        )
        if res.get("p_above_max") is not None:
            sub_detail += f"  ·  P(&gt;max)={float(res['p_above_max'])*100:.1f}%"
        if res.get("p_below_min") is not None:
            sub_detail += f"  ·  P(&lt;min)={float(res['p_below_min'])*100:.1f}%"
    elif res.get("type") == "multiple_choice":
        sub_detail = "Geometric log-prob pooled across 3 frontier personas (temperature 1.12)"

    pred_tbl = Table(
        [[
            Paragraph(f"<font color='#64748B' size='7.5'><b>SUBMITTED FORECAST</b></font><br/>{_esc(headline)}", s_big_pred),
            Paragraph(
                f"{sub_detail}<br/><font color='#4F46E5'><link href='{_esc(q_url)}'>{_esc(q_url)}</link></font>",
                s_small,
            ),
        ]],
        colWidths=[2.7 * inch, 4.7 * inch],
    )
    pred_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_BG),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(pred_tbl)
    story.append(Spacer(1, 8))

    # 3. Embedded Chart
    chart_png = _render_chart_png(res)
    if chart_png:
        img = RLImage(io.BytesIO(chart_png), width=7.2 * inch, height=(1.55 if res.get("type") == "binary" else 2.05) * inch, kind="proportional")
        story.append(img)
        story.append(Spacer(1, 4))

    # 4. Question Contract & Fine-Print Traps
    contract = evidence.get("question_contract") or {}
    if contract:
        traps = contract.get("resolution_traps") or []
        trap_html = "<br/>".join(f"• {_esc(t)}" for t in traps) if traps else "None flagged."
        c_rows = [
            [Paragraph(f"<b>Target Metric:</b> {_esc(contract.get('target_metric'))}", s_body)],
            [Paragraph(f"<b>Units / Window:</b> {_esc(contract.get('units_and_denominator'))}  |  <b>Deadline:</b> {_esc(contract.get('resolution_deadline'))}", s_small)],
            [Paragraph(f"<b>Key Fine-Print Traps:</b><br/>{trap_html}", s_body)],
        ]
        c_tbl = Table(c_rows, colWidths=[7.4 * inch])
        c_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
            ("BOX", (0, 0), (-1, -1), 0.7, AMBER_BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(KeepTogether([Paragraph("QUESTION CONTRACT &amp; RESOLUTION TRAPS", s_sec), c_tbl]))

    # 5. All-Neon Frontier Council Reasoning
    council_rows = []
    if res.get("type") == "binary" and res.get("passes"):
        for ps in res["passes"]:
            hdr = f"<b>{_esc(ps['role'])}</b> <font color='#64748B'>[{_esc(ps['model'])}]</font> — <font color='#4F46E5'><b>{ps['probability']*100:.1f}%</b></font>"
            council_rows.append([Paragraph(f"{hdr}<br/>{_esc(ps.get('rationale', ''))}", s_body)])
    elif res.get("rationales"):
        for role_label, rat in res["rationales"]:
            council_rows.append([Paragraph(f"<b>{_esc(role_label)}</b><br/>{_esc(rat)}", s_body)])
    else:
        for ln in (res.get("comment") or "").splitlines():
            if ln.strip():
                council_rows.append([Paragraph(_esc(ln.strip()), s_body)])

    if council_rows:
        r_tbl = Table(council_rows, colWidths=[7.4 * inch])
        r_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, SLATE_BG]),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(KeepTogether([Paragraph("FRONTIER COUNCIL DELIBERATION &amp; REASONING", s_sec), r_tbl]))

    # 6. Quantitative Data & External Prediction Markets
    q_series = evidence.get("quant_series") or []
    ext_mkts = evidence.get("external_markets") or []
    if q_series or ext_mkts:
        data_rows = [[
            Paragraph("<b>Source</b>", s_small),
            Paragraph("<b>Series / Market</b>", s_small),
            Paragraph("<b>Key Signal</b>", s_small),
        ]]
        for qs in q_series:
            if qs.get("source") == "FRED":
                sig = f"Latest {qs.get('latest_value')} ({qs.get('latest_date')}) | YoY {qs.get('yoy_pct_change')}% | Std {qs.get('recent_change_std')}"
                data_rows.append([Paragraph("FRED", s_small), Paragraph(_esc(qs.get("series_id")), s_small), Paragraph(_esc(sig), s_small)])
            else:
                sig = f"Price {qs.get('latest_price')} | 30d {qs.get('return_30d_pct')}% | AnnVol {qs.get('realized_annual_vol_pct')}%"
                data_rows.append([Paragraph("Yahoo", s_small), Paragraph(_esc(qs.get("ticker")), s_small), Paragraph(_esc(sig), s_small)])
        for em in ext_mkts[:4]:
            vol = em.get("volume_24h_usd") or em.get("volume_24h") or em.get("bettors") or ""
            sig = f"YES {float(em.get('yes_probability', 0))*100:.1f}% (vol/bettors: {vol})"
            data_rows.append([Paragraph(_esc(em.get("platform")), s_small), Paragraph(_esc((em.get("question") or "")[:65]), s_small), Paragraph(_esc(sig), s_small)])

        d_tbl = Table(data_rows, colWidths=[0.9 * inch, 3.6 * inch, 2.9 * inch])
        d_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), SLATE_BG),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(KeepTogether([Paragraph("STRUCTURED DATA &amp; EXTERNAL PREDICTION MARKETS", s_sec), d_tbl]))

    # 7. Research Highlights (2-Angle Search + Gap-Fill)
    brief_parts = []
    if evidence.get("google_search_brief"):
        brief_parts.append(evidence["google_search_brief"][:1400])
    if evidence.get("gap_fill_brief"):
        brief_parts.append("Gap-Fill Follow-Up:\n" + evidence["gap_fill_brief"][:900])
    if brief_parts:
        combined = "\n".join(brief_parts)
        cleaned_lines = [ln.strip() for ln in combined.splitlines() if ln.strip()][:16]
        formatted = "<br/>".join(_esc(re.sub(r"^\*\*|\*\*$", "", ln)) for ln in cleaned_lines)
        b_tbl = Table([[Paragraph(formatted, s_small)]], colWidths=[7.4 * inch])
        b_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SLATE_BG),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(KeepTogether([Paragraph("LIVE RESEARCH &amp; GAP-FILL HIGHLIGHTS", s_sec), b_tbl]))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(pdf_bytes)
    return pdf_bytes


def _build_html_email_body(question: dict, res: dict, stage: str) -> str:
    headline = _headline_prediction(res)
    q_url = question.get("url") or f"https://www.metaculus.com/questions/{question.get('post_id')}/"
    t_slug = question.get("tournament") or "FutureEval"
    comment_html = "<br/>".join(_esc(ln) for ln in (res.get("comment") or "").splitlines())
    return f"""
    <div style="font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;max-width:640px;margin:0 auto;color:#1E293B;">
      <div style="background:#0F172A;color:#FFFFFF;padding:18px 22px;border-radius:10px 10px 0 0;border-bottom:4px solid #4F46E5;">
        <div style="font-size:11px;letter-spacing:0.08em;color:#A5B4FC;font-weight:700;text-transform:uppercase;">
          Corduroy v5 · {_esc(t_slug)} · {_esc(stage)}
        </div>
        <div style="font-size:18px;font-weight:700;margin-top:6px;line-height:1.35;">
          {_esc(question.get("title", ""))}
        </div>
      </div>
      <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-top:none;padding:18px 22px;border-radius:0 0 10px 10px;">
        <div style="display:inline-block;background:#ECFDF5;color:#059669;border:1px solid #A7F3D0;border-radius:8px;padding:8px 14px;font-size:20px;font-weight:800;">
          {_esc(headline)}
        </div>
        <p style="font-size:13px;color:#475569;margin:12px 0;">
          Full visual forecast dossier (with charts, Question Contract, and evidence tables) is attached as a PDF.
          <br/><a href="{_esc(q_url)}" style="color:#4F46E5;font-weight:600;">View Question on Metaculus →</a>
        </p>
        <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:14px 16px;font-size:13px;line-height:1.55;">
          {comment_html}
        </div>
      </div>
    </div>
    """


def send_forecast_email(question: dict, evidence: dict, res: dict, stage: str = "initial") -> bool:
    """
    Generate PDF dossier and email it if notification credentials are configured.
    Supports:
      1. Resend API (`RESEND_API_KEY` + `NOTIFY_EMAIL`) — zero Gmail 2FA / DNS needed!
      2. SMTP (`SMTP_USER` + `SMTP_PASS` + `NOTIFY_EMAIL`, default smtp.gmail.com:465)
    Returns True if sent, False if notifications are not configured.
    """
    to_email = (os.environ.get("NOTIFY_EMAIL") or os.environ.get("SMTP_USER") or "").strip()
    resend_key = (os.environ.get("RESEND_API_KEY") or "").strip()
    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_PASS") or "").strip()

    if not to_email or (not resend_key and not (smtp_user and smtp_pass)):
        return False

    pdf_bytes = generate_forecast_pdf(question, evidence, res, stage=stage)
    headline = _headline_prediction(res)
    t_slug = question.get("tournament") or "FutureEval"
    subject = f"[Corduroy · {t_slug}] {headline} — {(question.get('title') or '')[:60]}"
    html_body = _build_html_email_body(question, res, stage=stage)
    filename = f"corduroy_{question.get('question_id', 'forecast')}.pdf"

    if resend_key:
        from_addr = (os.environ.get("EMAIL_FROM") or "Corduroy Bot <onboarding@resend.dev>").strip()
        payload = {
            "from": from_addr,
            "to": [to_email],
            "subject": subject,
            "html": html_body,
            "attachments": [
                {
                    "filename": filename,
                    "content": base64.b64encode(pdf_bytes).decode("ascii"),
                }
            ],
        }
        req = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {resend_key}",
                "Content-Type": "application/json",
                "User-Agent": "CorduroyForecaster/5.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            resp.read()
        print(f"  -> Emailed PDF dossier via Resend to {to_email} ({len(pdf_bytes):,} bytes)")
        return True

    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_email
    msg.attach(MIMEText(html_body, "html"))
    att = MIMEApplication(pdf_bytes, _subtype="pdf")
    att.add_header("Content-Disposition", "attachment", filename=filename)
    msg.attach(att)

    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, timeout=25) as server:
        server.login(smtp_user, smtp_pass)
        server.send_message(msg)
    print(f"  -> Emailed PDF dossier via SMTP to {to_email} ({len(pdf_bytes):,} bytes)")
    return True
