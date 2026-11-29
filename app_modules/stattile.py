"""StatTile class."""
from .common import *  # shared Qt imports, constants, and helpers

class StatTile(QFrame):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("tile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.value = make_label("—", 22, QFont.Weight.Bold, mono=True)
        layout.addWidget(self.value)
        layout.addWidget(make_label(title, 12, obj="muted", wrap=True))

    def set(self, text: str, color: str | None = None) -> None:
        self.value.setText(text)
        set_label_color(self.value, color or TEXT)

