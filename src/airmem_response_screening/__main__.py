"""Desktop and command-line entry point."""
import argparse
import sys
from pathlib import Path

from . import MANUSCRIPT


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['--batch']:
        argv.pop(0)
    parser = argparse.ArgumentParser(description=f'AirMem Response-Side Screening · {MANUSCRIPT}')
    sub = parser.add_subparsers(dest='command')
    scan = sub.add_parser('calculate', help='Analyze the 10 Hz acceleration and wind records')
    scan.add_argument('data', type=Path, help='Extracted 2022Q4 directory or its parent')
    scan.add_argument('output', type=Path, help='New or empty run directory')
    reproduce = sub.add_parser('reproduce', help='Calculate and export all manuscript figures')
    reproduce.add_argument('--data-root', required=True, type=Path, help='Extracted 2022Q4 directory or its parent')
    reproduce.add_argument('--output', required=True, type=Path, help='New or empty run directory')
    plot = sub.add_parser('plot', help='Generate figures from a completed run')
    plot.add_argument('output', type=Path, help='Completed run directory')
    plot.add_argument('figure', nargs='+', help='Figure numbers, or all')
    plot.add_argument('--data', type=Path, help='Relocated 2022Q4 inputs, if necessary')
    for command in (scan, reproduce):
        command.add_argument('--original-time', type=Path, help='Timestamped MAT directory or time-vector ZIP for Figure 3')
    for command, default in ((plot, 'en'), (reproduce, 'both')):
        command.add_argument('--language', choices=('en', 'cn', 'both'), default=default,
                             help=f'Figure language (default: {default})')
    args = parser.parse_args(argv)
    if args.command is None:
        from .desktop import start
        return start()
    if args.command == 'calculate':
        from .analysis import run
        print(run(args.data, args.output, original_root=args.original_time))
        return 0

    from .figures import export_figures, available_figures
    from .figure_style import figure_languages, require_figure_fonts

    languages = figure_languages(args.language)
    require_figure_fonts(languages)
    if args.command == 'reproduce':
        from .analysis import CALENDAR, resolve_monitoring, run
        data = resolve_monitoring(args.data_root)
        if args.original_time is None and not (data / CALENDAR).is_file():
            reproduce.error(f'Supply {CALENDAR} or --original-time to reproduce Figure 3.')
        run(data, args.output, original_root=args.original_time)
        numbers = available_figures(args.output)
    else:
        data = args.data
        if args.figure == ['all']:
            numbers = available_figures(args.output)
            if 3 not in numbers:
                print('Figure 3 skipped: no time index was supplied.')
        else:
            try:
                numbers = list(dict.fromkeys(int(n) for n in args.figure))
            except ValueError:
                plot.error('Supply figure numbers or the word all.')

    for _, _, png, _ in export_figures(numbers, args.output, data, languages):
        print(png, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
