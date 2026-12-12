"""Keep scientific labels and synthetic-data notices readable across platforms."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl

from battery_modeling import additional_figures, figures


class FigureFontTests(unittest.TestCase):
    def test_skip_unusable_font_and_prefer_chinese_over_latin(self):
        with patch.object(figures, "font_manager") as manager:
            names = ["DejaVu Sans", "WenQuanYi Micro Hei", "PingFang SC", "SimHei"]
            manager.fontManager.ttflist = [SimpleNamespace(name=n) for n in names]
            manager.FontProperties.side_effect = lambda family: family
            manager.findfont.side_effect = lambda name, **kw: name
            manager.get_font.side_effect = [
                OSError("stale font cache"),
                SimpleNamespace(get_char_index=lambda code: 0),
                SimpleNamespace(get_char_index=lambda code: 1),
            ]
            self.assertEqual(figures._figure_font(), "WenQuanYi Micro Hei")

    def test_missing_font_has_actionable_warning(self):
        with patch.object(figures, "_CJK_FAMILIES", ()):
            with self.assertWarnsRegex(UserWarning, "Install Noto Sans CJK SC"):
                self.assertEqual(figures._figure_font(), "DejaVu Sans")

    def test_both_exporters_use_the_same_font(self):
        for style in (figures._style, additional_figures._style):
            with self.subTest(style=style), mpl.rc_context():
                with patch.object(figures, "_figure_font", return_value="SimHei"):
                    self.assertEqual(style(), "SimHei")
                    self.assertEqual(mpl.rcParams["font.sans-serif"][0], "SimHei")
                    self.assertEqual(mpl.rcParams["svg.fonttype"], "none")
