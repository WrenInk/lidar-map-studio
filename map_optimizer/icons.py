"""Crisp procedural vector QIcons drawn with QPainter (zero external asset dependencies)."""

from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF


def _canvas(size: int = 24) -> tuple[QPixmap, QPainter]:
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing, True)
    return pix, p


def make_icon(name: str, color: str = "#e2e8f0", size: int = 22) -> QIcon:
    pix, p = _canvas(size)
    s = float(size)
    fg = QColor(color)
    pen = QPen(fg, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    if name == "open":
        path = QPainterPath()
        path.moveTo(s * 0.14, s * 0.30)
        path.lineTo(s * 0.40, s * 0.30)
        path.lineTo(s * 0.48, s * 0.40)
        path.lineTo(s * 0.86, s * 0.40)
        path.lineTo(s * 0.86, s * 0.80)
        path.lineTo(s * 0.14, s * 0.80)
        path.closeSubpath()
        p.drawPath(path)

    elif name in ("save", "save_as"):
        p.drawRoundedRect(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 2.5, 2.5)
        p.drawRect(QRectF(s * 0.32, s * 0.16, s * 0.34, s * 0.24))
        p.drawRect(QRectF(s * 0.30, s * 0.56, s * 0.40, s * 0.28))
        if name == "save_as":
            p.setPen(QPen(QColor("#38bdf8"), 2.0, Qt.SolidLine, Qt.RoundCap))
            cx, cy = s * 0.78, s * 0.76
            p.drawLine(QPointF(cx - 3.5, cy), QPointF(cx + 3.5, cy))
            p.drawLine(QPointF(cx, cy - 3.5), QPointF(cx, cy + 3.5))

    elif name == "undo":
        path = QPainterPath()
        path.moveTo(s * 0.24, s * 0.42)
        path.lineTo(s * 0.62, s * 0.42)
        path.cubicTo(s * 0.84, s * 0.42, s * 0.84, s * 0.76, s * 0.60, s * 0.76)
        path.lineTo(s * 0.38, s * 0.76)
        p.drawPath(path)
        p.drawLine(QPointF(s * 0.38, s * 0.26), QPointF(s * 0.22, s * 0.42))
        p.drawLine(QPointF(s * 0.38, s * 0.58), QPointF(s * 0.22, s * 0.42))

    elif name == "redo":
        path = QPainterPath()
        path.moveTo(s * 0.76, s * 0.42)
        path.lineTo(s * 0.38, s * 0.42)
        path.cubicTo(s * 0.16, s * 0.42, s * 0.16, s * 0.76, s * 0.40, s * 0.76)
        path.lineTo(s * 0.62, s * 0.76)
        p.drawPath(path)
        p.drawLine(QPointF(s * 0.62, s * 0.26), QPointF(s * 0.78, s * 0.42))
        p.drawLine(QPointF(s * 0.62, s * 0.58), QPointF(s * 0.78, s * 0.42))

    elif name == "reset":
        # Clean circular counter-clockwise reset arrow with crisp solid triangular head
        cx, cy = s * 0.50, s * 0.52
        r = s * 0.30
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)
        # Qt angles: 0 deg = 3 o'clock, positive = CCW. Draw from 135 deg CCW?
        # Draw arc from 140 deg clockwise by 285 deg (start=140, span=-285 -> ends at 215 deg? No:
        # start at 50 deg (top-right) going clockwise by -290 deg -> ends at 120 deg (top-left),
        # arrowhead at top-left pointing CCW (down-left)!)
        p.drawArc(rect, 130 * 16, -285 * 16)
        # Tip at 130 deg (top-left of circle), arrow pointing CCW (tangent angle = 130 + 90 = 220 deg in math coords)
        ang = math.radians(130.0)
        tx = cx + r * math.cos(ang)
        ty = cy - r * math.sin(ang)
        # Unit tangent pointing CCW along circle (dx, dy) in screen coords (y down):
        # d/dtheta (cos t, -sin t) = (-sin t, -cos t)
        ux, uy = -math.sin(ang), -math.cos(ang)
        # Outward normal (cos t, -sin t)
        nx, ny = math.cos(ang), -math.sin(ang)
        head_len = s * 0.24
        head_half = s * 0.14
        tip = QPointF(tx + ux * (head_len * 0.35), ty + uy * (head_len * 0.35))
        base_x = tx - ux * (head_len * 0.65)
        base_y = ty - uy * (head_len * 0.65)
        wing1 = QPointF(base_x + nx * head_half, base_y + ny * head_half)
        wing2 = QPointF(base_x - nx * head_half, base_y - ny * head_half)
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawPolygon(QPolygonF([tip, wing1, wing2]))

    elif name == "map_plain":
        # Clean 2D occupancy grid icon (3x3 pixel grid with a couple dark cells)
        m = s * 0.18
        cell = (s - 2 * m) / 3.0
        p.setPen(QPen(fg, 1.3))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(m, m, 3 * cell, 3 * cell), 2.0, 2.0)
        p.setPen(QPen(QColor(fg.red(), fg.green(), fg.blue(), 110), 1.0))
        for i in (1, 2):
            p.drawLine(QPointF(m + i * cell, m), QPointF(m + i * cell, m + 3 * cell))
            p.drawLine(QPointF(m, m + i * cell), QPointF(m + 3 * cell, m + i * cell))
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        for gx, gy in ((0, 0), (1, 0), (0, 1), (2, 2)):
            p.drawRect(QRectF(m + gx * cell + 0.8, m + gy * cell + 0.8, cell - 1.6, cell - 1.6))

    elif name == "fit":
        m, k = s * 0.18, s * 0.20
        # 4 corner framing marks
        for (x, y, dx, dy) in [
            (m, m, k, k),
            (s - m, m, -k, k),
            (m, s - m, k, -k),
            (s - m, s - m, -k, -k),
        ]:
            p.drawLine(QPointF(x, y), QPointF(x + dx, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy))

    elif name == "inflation":
        c = QPointF(s * 0.5, s * 0.5)
        p.setPen(QPen(QColor("#facc15"), 1.8))
        p.drawEllipse(c, s * 0.37, s * 0.37)
        p.setPen(QPen(QColor("#f87171"), 1.8))
        p.drawEllipse(c, s * 0.23, s * 0.23)
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawEllipse(c, s * 0.10, s * 0.10)

    elif name == "pcd":
        # Stylized 3D height-colored point cloud cluster
        dots = [
            (0.50, 0.20, "#ef4444"),
            (0.32, 0.32, "#f97316"),
            (0.68, 0.32, "#f97316"),
            (0.50, 0.44, "#eab308"),
            (0.24, 0.56, "#22c55e"),
            (0.50, 0.60, "#22c55e"),
            (0.76, 0.56, "#22c55e"),
            (0.35, 0.74, "#38bdf8"),
            (0.65, 0.74, "#38bdf8"),
            (0.50, 0.84, "#818cf8"),
        ]
        p.setPen(Qt.NoPen)
        for dx, dy, hex_c in dots:
            p.setBrush(QColor(hex_c))
            p.drawEllipse(QPointF(s * dx, s * dy), s * 0.085, s * 0.085)

    elif name == "compare":
        # Eye icon for instant visual comparison
        path = QPainterPath()
        path.moveTo(s * 0.12, s * 0.50)
        path.quadTo(s * 0.50, s * 0.14, s * 0.88, s * 0.50)
        path.quadTo(s * 0.50, s * 0.86, s * 0.12, s * 0.50)
        p.setPen(QPen(QColor("#fde68a"), 1.8))
        p.drawPath(path)
        p.setBrush(QColor("#fde68a"))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.13, s * 0.13)

    elif name == "brush":
        # Diagonal paintbrush
        p.drawLine(QPointF(s * 0.76, s * 0.20), QPointF(s * 0.40, s * 0.56))
        tip = QPainterPath()
        tip.moveTo(s * 0.40, s * 0.56)
        tip.cubicTo(s * 0.24, s * 0.56, s * 0.26, s * 0.74, s * 0.16, s * 0.82)
        tip.cubicTo(s * 0.34, s * 0.84, s * 0.46, s * 0.74, s * 0.46, s * 0.62)
        tip.closeSubpath()
        p.setBrush(fg)
        p.drawPath(tip)

    elif name == "rect":
        p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 45))
        p.drawRect(QRectF(s * 0.18, s * 0.24, s * 0.64, s * 0.52))

    elif name == "fill":
        # Tilted paint bucket + drop
        bucket = QPainterPath()
        bucket.moveTo(s * 0.22, s * 0.48)
        bucket.lineTo(s * 0.50, s * 0.20)
        bucket.lineTo(s * 0.74, s * 0.44)
        bucket.lineTo(s * 0.46, s * 0.72)
        bucket.closeSubpath()
        p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 55))
        p.drawPath(bucket)
        # Paint drop on right
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#38bdf8"))
        drop = QPainterPath()
        drop.moveTo(s * 0.80, s * 0.52)
        drop.quadTo(s * 0.90, s * 0.72, s * 0.80, s * 0.82)
        drop.quadTo(s * 0.70, s * 0.72, s * 0.80, s * 0.52)
        p.drawPath(drop)

    elif name == "measure":
        # Diagonal ruler with tick marks
        p.save()
        p.translate(s * 0.5, s * 0.5)
        p.rotate(-45)
        p.drawRoundedRect(QRectF(-s * 0.40, -s * 0.13, s * 0.80, s * 0.26), 1.5, 1.5)
        for t in (-0.24, -0.08, 0.08, 0.24):
            p.drawLine(QPointF(s * t, -s * 0.13), QPointF(s * t, 0.0))
        p.restore()

    elif name == "shape_square":
        p.setBrush(fg)
        p.drawRect(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52))

    elif name == "shape_circle":
        p.setBrush(fg)
        p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.27, s * 0.27)

    elif name == "pcd_load":
        # Small folder with blue dot
        path = QPainterPath()
        path.moveTo(s * 0.14, s * 0.30)
        path.lineTo(s * 0.42, s * 0.30)
        path.lineTo(s * 0.50, s * 0.40)
        path.lineTo(s * 0.86, s * 0.40)
        path.lineTo(s * 0.86, s * 0.80)
        path.lineTo(s * 0.14, s * 0.80)
        path.closeSubpath()
        p.drawPath(path)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#38bdf8"))
        p.drawEllipse(QPointF(s * 0.50, s * 0.60), s * 0.11, s * 0.11)

    elif name == "pcd_full":
        # Vertical expand arrows
        p.drawLine(QPointF(s * 0.50, s * 0.18), QPointF(s * 0.50, s * 0.82))
        p.drawLine(QPointF(s * 0.32, s * 0.34), QPointF(s * 0.50, s * 0.18))
        p.drawLine(QPointF(s * 0.68, s * 0.34), QPointF(s * 0.50, s * 0.18))
        p.drawLine(QPointF(s * 0.32, s * 0.66), QPointF(s * 0.50, s * 0.82))
        p.drawLine(QPointF(s * 0.68, s * 0.66), QPointF(s * 0.50, s * 0.82))

    elif name == "pcd_noground":
        # Ground baseline + upward arrow
        p.drawLine(QPointF(s * 0.18, s * 0.80), QPointF(s * 0.82, s * 0.80))
        p.drawLine(QPointF(s * 0.50, s * 0.66), QPointF(s * 0.50, s * 0.20))
        p.drawLine(QPointF(s * 0.32, s * 0.38), QPointF(s * 0.50, s * 0.20))
        p.drawLine(QPointF(s * 0.68, s * 0.38), QPointF(s * 0.50, s * 0.20))

    elif name == "goal":
        # Solid RViz-style green arrow pointing up
        p.setPen(QPen(QColor("#0f172a"), 1.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(QColor("#22c55e"))
        arrow = QPolygonF(
            [
                QPointF(s * 0.42, s * 0.84),
                QPointF(s * 0.42, s * 0.44),
                QPointF(s * 0.24, s * 0.44),
                QPointF(s * 0.50, s * 0.14),
                QPointF(s * 0.76, s * 0.44),
                QPointF(s * 0.58, s * 0.44),
                QPointF(s * 0.58, s * 0.84),
            ]
        )
        p.drawPolygon(arrow)

    elif name == "keepout":
        # Red prohibition circle with diagonal slash
        p.setPen(QPen(QColor("#f87171"), 1.9, Qt.SolidLine, Qt.RoundCap))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), s * 0.32, s * 0.32)
        p.drawLine(QPointF(s * 0.28, s * 0.28), QPointF(s * 0.72, s * 0.72))

    elif name == "speed":
        # Amber speedometer arc + needle
        p.setPen(QPen(QColor("#fbbf24"), 1.8, Qt.SolidLine, Qt.RoundCap))
        rect = QRectF(s * 0.16, s * 0.24, s * 0.68, s * 0.68)
        p.drawArc(rect, 0, 180 * 16)
        p.drawLine(QPointF(s * 0.50, s * 0.58), QPointF(s * 0.70, s * 0.38))
        p.setBrush(QColor("#fbbf24"))
        p.drawEllipse(QPointF(s * 0.50, s * 0.58), s * 0.07, s * 0.07)

    elif name == "eraser":
        # Tilted eraser block
        poly = QPolygonF(
            [
                QPointF(s * 0.20, s * 0.62),
                QPointF(s * 0.56, s * 0.26),
                QPointF(s * 0.80, s * 0.50),
                QPointF(s * 0.52, s * 0.78),
                QPointF(s * 0.34, s * 0.78),
            ]
        )
        p.drawPolygon(poly)
        p.drawLine(QPointF(s * 0.20, s * 0.78), QPointF(s * 0.82, s * 0.78))

    elif name == "next_stage":
        p.drawLine(QPointF(s * 0.22, s * 0.50), QPointF(s * 0.76, s * 0.50))
        p.drawLine(QPointF(s * 0.56, s * 0.30), QPointF(s * 0.76, s * 0.50))
        p.drawLine(QPointF(s * 0.56, s * 0.70), QPointF(s * 0.76, s * 0.50))

    elif name == "prev_stage":
        p.drawLine(QPointF(s * 0.78, s * 0.50), QPointF(s * 0.24, s * 0.50))
        p.drawLine(QPointF(s * 0.44, s * 0.30), QPointF(s * 0.24, s * 0.50))
        p.drawLine(QPointF(s * 0.44, s * 0.70), QPointF(s * 0.24, s * 0.50))

    elif name == "polygon":
        pts = [
            QPointF(s * 0.24, s * 0.28),
            QPointF(s * 0.72, s * 0.20),
            QPointF(s * 0.82, s * 0.62),
            QPointF(s * 0.48, s * 0.82),
            QPointF(s * 0.18, s * 0.60),
        ]
        p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 45))
        p.drawPolygon(QPolygonF(pts))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#38bdf8"))
        for pt in pts:
            p.drawEllipse(pt, s * 0.065, s * 0.065)

    elif name == "restore":
        # Brush with amber restore arc
        p.setPen(QPen(QColor("#fbbf24"), 1.7, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 40 * 16, 230 * 16)
        p.drawLine(QPointF(s * 0.24, s * 0.22), QPointF(s * 0.17, s * 0.36))
        p.drawLine(QPointF(s * 0.32, s * 0.32), QPointF(s * 0.17, s * 0.36))
        p.setPen(pen)
        p.drawLine(QPointF(s * 0.76, s * 0.40), QPointF(s * 0.50, s * 0.66))
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        p.drawEllipse(QPointF(s * 0.46, s * 0.70), s * 0.09, s * 0.09)

    elif name == "denoise":
        # 4-point sparkle + cleared speckles
        star = QPainterPath()
        cx, cy = s * 0.54, s * 0.46
        r_out, r_in = s * 0.30, s * 0.10
        star.moveTo(cx, cy - r_out)
        star.lineTo(cx + r_in, cy - r_in)
        star.lineTo(cx + r_out, cy)
        star.lineTo(cx + r_in, cy + r_in)
        star.lineTo(cx, cy + r_out)
        star.lineTo(cx - r_in, cy + r_in)
        star.lineTo(cx - r_out, cy)
        star.lineTo(cx - r_in, cy - r_in)
        star.closeSubpath()
        p.setPen(QPen(QColor("#38bdf8"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(QColor(56, 189, 248, 80))
        p.drawPath(star)
        p.setPen(Qt.NoPen)
        p.setBrush(fg)
        for dx, dy in ((0.22, 0.74), (0.34, 0.80), (0.20, 0.26)):
            p.drawEllipse(QPointF(s * dx, s * dy), s * 0.055, s * 0.055)

    elif name == "solidify":
        # Hollow square being solidified
        p.setPen(QPen(fg, 1.8))
        p.setBrush(QColor(fg.red(), fg.green(), fg.blue(), 190))
        p.drawRoundedRect(QRectF(s * 0.20, s * 0.20, s * 0.60, s * 0.60), 2.0, 2.0)
        p.setPen(QPen(QColor("#22c55e"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawLine(QPointF(s * 0.36, s * 0.52), QPointF(s * 0.47, s * 0.63))
        p.drawLine(QPointF(s * 0.47, s * 0.63), QPointF(s * 0.66, s * 0.39))

    elif name == "crop_pad":
        # Classic overlapping crop corners
        p.drawLine(QPointF(s * 0.28, s * 0.16), QPointF(s * 0.28, s * 0.72))
        p.drawLine(QPointF(s * 0.28, s * 0.72), QPointF(s * 0.84, s * 0.72))
        p.drawLine(QPointF(s * 0.16, s * 0.28), QPointF(s * 0.72, s * 0.28))
        p.drawLine(QPointF(s * 0.72, s * 0.28), QPointF(s * 0.72, s * 0.84))

    elif name == "sun":
        cx, cy = s * 0.50, s * 0.50
        p.setPen(QPen(QColor("#f59e0b"), 1.8, Qt.SolidLine, Qt.RoundCap))
        p.drawEllipse(QPointF(cx, cy), s * 0.18, s * 0.18)
        for k in range(8):
            ang = math.radians(k * 45.0)
            p.drawLine(
                QPointF(cx + math.cos(ang) * s * 0.27, cy + math.sin(ang) * s * 0.27),
                QPointF(cx + math.cos(ang) * s * 0.37, cy + math.sin(ang) * s * 0.37),
            )

    elif name == "moon":
        p.setPen(QPen(QColor("#3b82f6"), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        path = QPainterPath()
        path.moveTo(s * 0.62, s * 0.20)
        path.cubicTo(s * 0.34, s * 0.22, s * 0.22, s * 0.48, s * 0.34, s * 0.70)
        path.cubicTo(s * 0.46, s * 0.88, s * 0.72, s * 0.84, s * 0.80, s * 0.66)
        path.cubicTo(s * 0.58, s * 0.68, s * 0.48, s * 0.44, s * 0.62, s * 0.20)
        p.drawPath(path)

    p.end()
    return QIcon(pix)


def make_swatch_icon(hex_color: str, border_color: str = "#64748b", size: int = 20) -> QIcon:
    pix, p = _canvas(size)
    p.setBrush(QColor(hex_color))
    p.setPen(QPen(QColor(border_color), 1.5))
    p.drawRoundedRect(QRectF(2.0, 2.0, size - 4.0, size - 4.0), 3.5, 3.5)
    p.end()
    return QIcon(pix)
