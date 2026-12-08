"""Runtime language switching. English is the source language and needs no catalogue."""

from __future__ import annotations

from importlib import resources

from PySide6.QtCore import QCoreApplication, QLocale, QSettings, QTranslator

LANGUAGES = ("en", "ga")

_translator: QTranslator | None = None


def _settings() -> QSettings:
    return QSettings("Gotha", "Gotha")


def current_language() -> str:
    code = _settings().value("language", "en", type=str)
    return code if code in LANGUAGES else "en"


def set_language(app: QCoreApplication, code: str) -> None:
    """Install the catalogue for `code`, set the locale and remember the choice."""
    global _translator
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language: {code!r}")
    translator = None
    if code == "ga":
        translator = QTranslator(app)
        catalogue = resources.files("gotha").joinpath("i18n/gotha_ga.qm")
        with resources.as_file(catalogue) as path:
            if not translator.load(str(path)):
                raise OSError(f"Cannot load translation catalogue: {path}")
    if _translator is not None:
        app.removeTranslator(_translator)
    _translator = translator
    if translator is not None:
        app.installTranslator(translator)
    QLocale.setDefault(QLocale(code))
    _settings().setValue("language", code)
