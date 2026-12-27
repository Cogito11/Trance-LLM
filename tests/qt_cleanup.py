"""Shared clean-up for the tests that open the main window.

Closing a window only hides it: the test object still holds it, so it stays alive for the whole run. Every theme change
restyles every widget that is alive, so each window left behind made all the tests after it slower, until a handful of
them took minutes each.
"""
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from gui.app import MainWindow


def destroy_windows():
    """Close any main window still open and delete them all, now rather than whenever Qt next gets around to it."""
    for widget in QApplication.topLevelWidgets():
        if isinstance(widget, MainWindow):
            if widget.isVisible(): widget.close()
            widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
