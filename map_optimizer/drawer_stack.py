"""Horizontal drawer-style sliding QStackedWidget for smooth stage transitions."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import (
    QEasingCurve,
    QParallelAnimationGroup,
    QPoint,
    QPropertyAnimation,
    pyqtSignal,
)
from PyQt5.QtWidgets import QStackedWidget, QWidget


class SlidingStackedWidget(QStackedWidget):
    """QStackedWidget that transitions pages with a horizontal drawer slide animation."""

    slideFinished = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None, duration_ms: int = 220) -> None:
        super().__init__(parent)
        self._duration_ms: int = int(duration_ms)
        self._anim_group: Optional[QParallelAnimationGroup] = None
        self._animating: bool = False
        self._pending_index: Optional[int] = None

    @property
    def is_animating(self) -> bool:
        return self._animating

    def slide_to_index(self, next_index: int, animate: bool = True) -> None:
        if next_index < 0 or next_index >= self.count():
            return
        curr_index = self.currentIndex()
        if next_index == curr_index:
            return

        # Instant switch if animation disabled, widget not yet laid out, or already animating
        w = self.width()
        if not animate or not self.isVisible() or w <= 2 or self._animating:
            if self._anim_group is not None:
                self._anim_group.stop()
                self._anim_group = None
            self._animating = False
            self.setCurrentIndex(next_index)
            self.slideFinished.emit(next_index)
            return

        curr_widget = self.widget(curr_index)
        next_widget = self.widget(next_index)
        if curr_widget is None or next_widget is None:
            self.setCurrentIndex(next_index)
            self.slideFinished.emit(next_index)
            return

        direction = 1 if next_index > curr_index else -1
        offset_x = direction * w

        next_widget.setGeometry(self.rect())
        next_widget.move(offset_x, 0)
        next_widget.show()
        next_widget.raise_()

        anim_curr = QPropertyAnimation(curr_widget, b"pos", self)
        anim_curr.setDuration(self._duration_ms)
        anim_curr.setStartValue(QPoint(0, 0))
        anim_curr.setEndValue(QPoint(-offset_x, 0))
        anim_curr.setEasingCurve(QEasingCurve.OutCubic)

        anim_next = QPropertyAnimation(next_widget, b"pos", self)
        anim_next.setDuration(self._duration_ms)
        anim_next.setStartValue(QPoint(offset_x, 0))
        anim_next.setEndValue(QPoint(0, 0))
        anim_next.setEasingCurve(QEasingCurve.OutCubic)

        group = QParallelAnimationGroup(self)
        group.addAnimation(anim_curr)
        group.addAnimation(anim_next)

        self._animating = True
        self._pending_index = next_index
        self._anim_group = group

        def _on_done() -> None:
            self.setCurrentIndex(next_index)
            curr_widget.hide()
            curr_widget.move(0, 0)
            next_widget.move(0, 0)
            self._animating = False
            self._pending_index = None
            self._anim_group = None
            self.slideFinished.emit(next_index)

        group.finished.connect(_on_done)
        group.start()
