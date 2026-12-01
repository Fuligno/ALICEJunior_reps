"""Run with python -m unittest -v test_junior_plots.py."""
from datetime import date
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch
import numpy as np
import pandas as pd
from JuniorPlotSuite import load_inputs, snapshot, summary, continent_summary, category, canonical_country, bar_plot, filename, COLORS, MEMBERS_COLOR, pie_palette, pie_plot
from JuniorData import reference_dates


class PlotsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.members = pd.DataFrame([
            ['A', '1', 'Italy', 'PhD student', 'Inactive', '2000-01-01', '2010-12-31', ''],
            ['A', '1', 'France', 'Postdoc', 'Active', '2011-01-01', '', '2021-12-01'],
            ['B', '2', 'Italy', 'Master student', 'Active', '2020-01-01', '', ''],
            ['C', '3', 'Italy', 'Senior', 'Active', '2000-01-01', '', ''],
            ['D', '4', 'France', 'Postdoc', 'Active', '2020-01-01', '', '2020-11-30'],
            ['E', '5', 'Japan', 'Senior', 'Active', '2020-01-01', '', ''],
        ], columns=['Member Name', 'Person ID', 'Country', 'Category', 'Status', 'Start Date', 'End Date', 'PhD Date'])
        self.apps = pd.DataFrame([
            ['A', 'Juniors member', 'Active', '2000-01-01', ''],
            ['B', 'Juniors member', 'Active', '2020-01-01', ''],
            ['D', 'Juniors member', 'Active', '2020-01-01', ''],
        ], columns=['Member', 'Appointment', 'Status', 'Start Date', 'End Date'])
        self.emp = self.root / 'employment.csv'
        self.app = self.root / 'appointment.csv'
        self.members.to_csv(self.emp, index=False)
        self.apps.to_csv(self.app, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fifth_anniversary_and_country_move(self):
        m, a = load_inputs(self.emp, self.app, True)
        frame = snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')
        self.assertEqual(len(frame), 5)
        self.assertEqual(summary(frame)['Scientific Juniors'].sum(), 2)
        france = frame.loc[frame['Country'].eq('France')]
        self.assertEqual(france['_scientific'].sum(), 1)
        later = snapshot(m, a, date(2026, 12, 2), True, 'PhD Date', 'error')
        self.assertEqual(later['_scientific'].sum(), 1)
        old = snapshot(m, a, date(2010, 12, 1), True, 'PhD Date', 'error')
        self.assertEqual(set(old['Country']), {'Italy'})
        self.assertEqual(old['_scientific'].sum(), 1)

    def test_duplicate_job_and_expired_appointment(self):
        self.members = pd.concat([self.members, self.members.iloc[[2]]], ignore_index=True)
        self.members.to_csv(self.emp, index=False)
        self.apps.loc[self.apps['Member'].eq('B'), 'End Date'] = '2025-01-01'
        self.apps.to_csv(self.app, index=False)
        m, a = load_inputs(self.emp, self.app, True)
        frame = snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')
        self.assertEqual(len(frame), 5)
        self.assertEqual(frame['_scientific'].sum(), 1)

    def test_missing_phd_is_explicit(self):
        self.members['PhD Date'] = ''
        self.members.to_csv(self.emp, index=False)
        m, a = load_inputs(self.emp, self.app, True)
        with self.assertRaisesRegex(ValueError, 'lack PhD Date'):
            snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')

    def add_ambiguous_member(self):
        duplicate = self.members.loc[self.members['Member Name'].eq('B')].copy()
        duplicate['Person ID'] = '6'
        self.members = pd.concat([self.members, duplicate], ignore_index=True)
        self.members.to_csv(self.emp, index=False)

    def test_ambiguous_names_require_opt_in(self):
        self.add_ambiguous_member()
        with self.assertRaisesRegex(ValueError, '--ambiguous-names skip'):
            load_inputs(self.emp, self.app, True)

    def test_skip_ambiguous_appointments_preserves_member_totals(self):
        self.add_ambiguous_member()
        for history in (True, False):
            with self.subTest(history=history):
                with self.assertWarnsRegex(UserWarning, 'Skipping 1 Junior appointment rows'):
                    m, a = load_inputs(self.emp, self.app, history, 'skip')
                frame = snapshot(m, a, date(2026, 12, 1), history, 'PhD Date', 'error')
                self.assertEqual(len(frame), 6)
                self.assertEqual(frame['_scientific'].sum(), 1)
                self.assertEqual(frame.loc[frame['Member Name'].eq('B'), '_person'].nunique(), 2)
                self.assertFalse(frame.loc[frame['Member Name'].eq('B'), '_junior'].any())

    def test_skip_does_not_infer_an_ambiguous_missing_id(self):
        self.add_ambiguous_member()
        missing_id = self.members.loc[self.members['Member Name'].eq('B')].iloc[[0]].copy()
        missing_id['Person ID'] = ''
        self.members = pd.concat([self.members, missing_id], ignore_index=True)
        self.members.to_csv(self.emp, index=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            m, a = load_inputs(self.emp, self.app, True, 'skip')
        self.assertTrue(any('1 employment rows' in str(w.message) for w in caught))
        frame = snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')
        self.assertEqual(len(frame), 6)

    def test_skip_all_ambiguous_appointments_allows_zero_juniors(self):
        self.add_ambiguous_member()
        self.apps.loc[self.apps['Member'].eq('B')].to_csv(self.app, index=False)
        with self.assertWarns(UserWarning):
            m, a = load_inputs(self.emp, self.app, True, 'skip')
        self.assertTrue(a.empty)
        frame = snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')
        self.assertEqual(len(frame), 6)
        self.assertEqual(frame['_junior'].sum(), 0)

    def test_cli_skips_ambiguous_names(self):
        self.add_ambiguous_member()
        output = self.root / 'skipped'
        result = subprocess.run([
            sys.executable, str(Path(__file__).with_name('JuniorPlotSuite.py')),
            str(self.emp), str(self.app), '--date', '2026-12-01',
            '--ambiguous-names', 'skip', '--only', 'history', '--years', '1',
            '--output-dir', str(output),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Skipping 1 Junior appointment rows', result.stderr)
        history = pd.read_csv(output / 'history' / 'counts.csv')
        total = history.loc[history['Scope'].eq('ALICE total')].iloc[0]
        self.assertEqual(total['Active members'], 6)
        self.assertEqual(total['Scientific Juniors'], 1)

    def test_aggregation_and_percent_denominators(self):
        m, a = load_inputs(self.emp, self.app, True)
        frame = snapshot(m, a, date(2026, 12, 1), True, 'PhD Date', 'error')
        table = summary(frame)
        regions = continent_summary(table, {})
        self.assertEqual(regions.iloc[0]['Active members'], 5)
        self.assertEqual(regions.loc['Europe', 'Active members'], 4)
        self.assertEqual(regions.loc['Europe', 'Scientific Juniors'], 2)
        self.assertEqual(table.loc['Italy', 'MSc'], 1)
        with self.assertRaisesRegex(ValueError, 'Unmapped'):
            continent_summary(table.rename(index={'Italy': 'Atlantis'}), {})

    def test_categories_and_dates(self):
        for label, expected in [('B.Sc. students', 'BSc'), ('MSc', 'MSc'), ('Ph.D. student', 'PhD'), ('Postdoc (<= 5 years after PhD)', 'Postdoc')]:
            self.assertEqual(category(label), expected)
        self.assertEqual(reference_dates(date(2024, 2, 29), 2), [date(2023, 2, 28), date(2024, 2, 29)])

    def test_slovak_republic_continent_alias(self):
        table = pd.DataFrame({
            'Active members': [10, 20, 5],
            'Scientific Juniors': [4, 6, 2],
        }, index=['Slovak Republic', 'Slovakia', 'Japan'])
        regions = continent_summary(table, {})
        self.assertEqual(regions.loc['Europe', 'Active members'], 30)
        self.assertEqual(regions.loc['Europe', 'Scientific Juniors'], 10)
        self.assertEqual(regions.loc['ALICE total', 'Active members'], 35)
        # Grouping for continent plots does not rename dataset country labels.
        self.assertEqual(table.index.tolist(), ['Slovak Republic', 'Slovakia', 'Japan'])
        overridden = continent_summary(table, {'Slovak Republic': 'Custom area'})
        self.assertEqual(overridden.loc['Custom area', 'Active members'], 30)

    def test_country_synonyms_have_stable_labels(self):
        examples = {
            '  slovak   republic ': 'Slovakia', 'SLOVAKIA': 'Slovakia',
            'Czechia': 'Czech Republic', 'UK': 'United Kingdom',
            'United States of America': 'United States', 'U.S.A.': 'United States',
            'Russian Federation': 'Russia', 'Korea, Republic of': 'South Korea',
            'Türkiye': 'Turkey', "China, People's Republic of": 'China',
            'Viet Nam': 'Vietnam',
        }
        for value, expected in examples.items():
            with self.subTest(value=value):
                self.assertEqual(canonical_country(value), expected)
                self.assertEqual(canonical_country(expected), expected)
        self.assertEqual(canonical_country('Czechoslovakia'), 'Czechoslovakia')
        self.assertEqual(canonical_country('North Korea'), 'North Korea')
        self.assertEqual(canonical_country('Atlantis'), 'Atlantis')
        self.assertEqual(canonical_country(pd.NA), 'Unknown')

    def test_country_synonyms_merge_before_snapshots(self):
        self.members.loc[self.members['Member Name'].eq('B'), 'Country'] = 'Slovakia'
        self.members.loc[self.members['Member Name'].eq('C'), 'Country'] = 'Slovak Republic'
        self.members.to_csv(self.emp, index=False)
        for historical in (True, False):
            with self.subTest(historical=historical):
                members, apps = load_inputs(self.emp, self.app, historical)
                self.assertNotIn('Slovak Republic', set(members['Country']))
                frame = snapshot(members, apps, date(2026, 12, 1), historical, 'PhD Date', 'error')
                counts = summary(frame)
                self.assertEqual(counts.loc['Slovakia', 'Active members'], 2)
                self.assertEqual(counts.loc['Slovakia', 'Scientific Juniors'], 1)
                self.assertEqual(counts['Active members'].sum(), 5)
                self.assertEqual(counts['Scientific Juniors'].sum(), 2)

    def test_conflicting_synonym_continent_overrides(self):
        table = pd.DataFrame({'Active members': [10]}, index=['Slovakia'])
        with self.assertRaisesRegex(ValueError, 'Conflicting continent overrides'):
            continent_summary(table, {'Slovakia': 'Europe', 'Slovak Republic': 'Asia'})

    def test_cli_all_plots_merge_country_synonyms(self):
        self.members.loc[self.members['Member Name'].eq('B'), 'Country'] = 'Slovakia'
        self.members.loc[self.members['Member Name'].eq('C'), 'Country'] = 'Slovak Republic'
        # The older job also uses an alias, so history must have one scope.
        self.members.loc[self.members['Status'].eq('Inactive'), 'Country'] = 'Slovak Republic'
        self.members.to_csv(self.emp, index=False)
        output = self.root / 'merged'
        result = subprocess.run([
            sys.executable, str(Path(__file__).with_name('JuniorPlotSuite.py')),
            str(self.emp), str(self.app), '--date', '2026-12-01',
            '--years', '2', '--output-dir', str(output),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in ('history', 'pies'):
            paths = list((output / folder).glob('*.png'))
            self.assertEqual(len(paths), 4)
            self.assertEqual(len([p for p in paths if p.name.startswith('slovakia_')]), 1)
            self.assertFalse(any(p.name.startswith('slovak_republic_') for p in paths))
        history = pd.read_csv(output / 'history' / 'counts.csv')
        self.assertEqual(set(history['Scope']), {'ALICE total', 'France', 'Slovakia', 'Japan'})
        bars = pd.read_csv(output / 'bars' / 'country_counts.csv', index_col=0)
        self.assertEqual(bars.loc['Slovakia', 'Active members'], 2)
        self.assertEqual(bars.loc['Slovakia', 'Scientific Juniors'], 1)
        regions = pd.read_csv(output / 'bars' / 'continent_counts.csv', index_col=0)
        self.assertEqual(regions.loc['Europe', 'Active members'], 4)
        self.assertEqual(regions.loc['ALICE total', 'Active members'], 5)

    def test_cli_all_plots(self):
        output = self.root / 'plots'
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('JuniorPlotSuite.py')), str(self.emp), str(self.app), '--date', '2026-12-01', '--output-dir', str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(list((output / 'history').glob('*.png'))), 4)
        self.assertEqual(len(list((output / 'pies').glob('*.png'))), 4)
        self.assertEqual(len(list((output / 'bars').glob('*.png'))), 3)
        history = pd.read_csv(output / 'history' / 'counts.csv')
        self.assertEqual(len(history), 80)
        last = history.loc[history['Date'].eq('2026-12-01')]
        self.assertEqual(last.loc[last['Scope'].eq('ALICE total'), 'Active members'].iloc[0], 5)
        self.assertTrue(all(p.stat().st_size > 10000 for p in output.rglob('*.png')))

    def test_percentage_bars_render_beside_member_counts(self):
        # Include a 100% stack to check the full right-axis extent, and a
        # smaller second group so x autoscaling cannot silently shift bars.
        from matplotlib.colors import to_rgb
        import matplotlib.pyplot as plt
        table = pd.DataFrame({
            'Active members': [100, 40], 'BSc': [10, 0], 'MSc': [20, 10],
            'PhD': [30, 0], 'Postdoc': [40, 0],
        }, index=['Italy', 'Japan'])
        table['Scientific Juniors'] = table[list(COLORS)].sum(axis=1)
        for regions in (False, True):
            with self.subTest(regions=regions):
                figures = []
                with patch('JuniorPlotSuite.save', side_effect=lambda fig, path: figures.append(fig)):
                    bar_plot(table, date(2026, 12, 1), self.root / 'bars.png', True, regions)
                fig = figures[0]
                try:
                    fig.canvas.draw()
                    pixels = np.asarray(fig.canvas.buffer_rgba())
                    ax = fig.axes[0].child_axes[0]
                    def assert_pixel(x, y, color):
                        px, py = ax.transData.transform((x, y))
                        actual = pixels[pixels.shape[0] - 1 - int(py), int(px), :3] / 255
                        np.testing.assert_allclose(actual, to_rgb(color), atol=.015)
                    # Actual rendered pixels must contain both adjacent bars.
                    assert_pixel(-.19, 50, MEMBERS_COLOR)
                    assert_pixel(1 - .19, 20, MEMBERS_COLOR)
                    upper = ax.get_ylim()[1]
                    for pct, color in zip([5, 20, 45, 80], COLORS.values()):
                        assert_pixel(.19, pct * upper / 100, color)
                    right = ax.child_axes[0]
                    np.testing.assert_allclose(right.get_ylim(), [0, 100])
                finally:
                    plt.close(fig)

    def test_pie_palette_reserves_scientific_colors_without_repeats(self):
        from matplotlib.colors import to_hex
        # Exceeds tab20 and the supplementary palettes to exercise extension.
        others = [f'Non-scientific category {i:02}' for i in range(80)]
        palette = pie_palette([*COLORS, 'Other', *others])
        colors = [to_hex(c) for c in palette.values()]
        self.assertEqual(len(colors), len(set(colors)))
        for cat, color in COLORS.items():
            self.assertEqual(palette[cat], color)
        reserved = {to_hex(c) for c in COLORS.values()} | {'#7f7f7f'}
        self.assertTrue(all(to_hex(palette[c]) not in reserved for c in others))
        self.assertEqual(palette, pie_palette(list(reversed([*COLORS, 'Other', *others]))))

    def test_pie_wedges_keep_category_colors_across_countries(self):
        from matplotlib.colors import to_hex
        import matplotlib.pyplot as plt
        categories = ['Bachelor student', 'Master student', 'PhD student', 'Postdoc', 'Engineer', 'Technician', 'Other']
        active = pd.DataFrame([
            {'Country': country, 'Category': cat, '_junior': True}
            for country in ('Italy', 'France') for cat in categories
        ])
        palette = pie_palette(categories[4:])
        seen = {}
        for scope in ('ALICE total', 'Italy', 'France'):
            figures = []
            subset = active if scope == 'ALICE total' else active.loc[active['Country'].eq(scope)]
            with patch('JuniorPlotSuite.save', side_effect=lambda fig, path: figures.append(fig)):
                pie_plot(subset, scope, date(2026, 12, 1), self.root / 'pie.png', palette, set())
            fig = figures[0]
            try:
                ax = fig.axes[0]
                labels = [text.get_text().rsplit(' (', 1)[0] for text in ax.get_legend().get_texts()]
                wedges = dict(zip(labels, [to_hex(p.get_facecolor()) for p in ax.patches]))
                self.assertEqual(len(wedges), 7)
                self.assertEqual(len(set(wedges.values())), len(wedges))
                for cat, color in wedges.items():
                    self.assertEqual(color, to_hex(palette[cat]))
                    self.assertEqual(color, seen.setdefault(cat, color))
            finally:
                plt.close(fig)

    def test_cli_excludes_currently_inactive_countries_and_stale_pngs(self):
        former = pd.DataFrame([
            ['F', '6', 'Canada', 'Senior', 'Inactive', '2000-01-01', '2020-12-31', ''],
        ], columns=self.members.columns)
        pd.concat([self.members, former], ignore_index=True).to_csv(self.emp, index=False)
        output = self.root / 'filtered'
        for folder in ('history', 'pies'):
            target = output / folder
            target.mkdir(parents=True)
            (target / (filename('Canada') + '.png')).write_bytes(b'old generated plot')
            (target / 'my_notes.png').write_bytes(b'unrelated file')
        result = subprocess.run([
            sys.executable, str(Path(__file__).with_name('JuniorPlotSuite.py')),
            str(self.emp), str(self.app), '--date', '2026-12-01',
            '--years', '20', '--output-dir', str(output),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for folder in ('history', 'pies'):
            self.assertFalse((output / folder / (filename('Canada') + '.png')).exists())
            self.assertTrue((output / folder / 'my_notes.png').exists())
            # Japan has active members and zero Juniors: it must still be kept.
            self.assertTrue((output / folder / (filename('Japan') + '.png')).exists())
        history = pd.read_csv(output / 'history' / 'counts.csv')
        self.assertNotIn('Canada', set(history['Scope']))
        self.assertEqual(set(history['Scope']), {'ALICE total', 'Italy', 'France', 'Japan'})
        # The global ALICE history retains the actual membership of each year.
        past = history.loc[history['Scope'].eq('ALICE total') & history['Year'].eq(2010)]
        self.assertEqual(past['Active members'].iloc[0], 3)
        for name in ('country_counts.csv', 'continent_counts.csv'):
            bars = pd.read_csv(output / 'bars' / name, index_col=0)
            self.assertNotIn('Canada', bars.index)
            self.assertNotIn('North America', bars.index)
        # Snapshot-only mode must apply the same filter without date history.
        result = subprocess.run([
            sys.executable, str(Path(__file__).with_name('JuniorPlotSuite.py')),
            str(self.emp), str(self.app), '--date', '2026-12-01',
            '--only', 'pies', '--output-dir', str(output),
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((output / 'pies' / (filename('Canada') + '.png')).exists())


if __name__ == '__main__':
    unittest.main()
