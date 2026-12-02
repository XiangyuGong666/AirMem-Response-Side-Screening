"""Matplotlib settings shared by the manuscript renderers and export."""
from matplotlib import font_manager


FIGURE_STYLE = {
    'font.family': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'pdf.fonttype': 42,
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
}
CHINESE_FONTS = ('SimSun', 'Noto Serif CJK SC', 'Source Han Serif SC', 'Microsoft YaHei')


def figure_languages(selection):
    if selection == 'both':
        return ('en', 'cn')
    if selection in ('en', 'cn'):
        return (selection,)
    raise ValueError(f'Unsupported figure language: {selection}')


def require_figure_fonts(languages):
    if 'cn' in languages and not any(
        font.name in CHINESE_FONTS for font in font_manager.fontManager.ttflist
    ):
        raise RuntimeError('Chinese figure export requires SimSun or Noto Serif CJK SC.')


def figure_style(language):
    if language == 'cn':
        require_figure_fonts((language,))
        families = {font.name for font in font_manager.fontManager.ttflist}
        chinese_family = next(font for font in CHINESE_FONTS if font in families)
        return {**FIGURE_STYLE, 'font.family': ['Times New Roman', chinese_family, 'DejaVu Serif']}
    return FIGURE_STYLE
