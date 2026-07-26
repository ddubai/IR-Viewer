import sys

from loguru import logger
from PyQt6.QtWidgets import QApplication

from src.core.logging_setup import init_logging
from src.ui.main_window import MainWindow


def main() -> int:
    init_logging()
    logger.info("IR-Viewer starting")
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
