"""Run with python -m unittest -v test_junior_plots.py."""
from datetime import date
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import pandas as pd
from JuniorPlotSuite import load_inputs, snapshot, summary, continent_summary, category, canonical_country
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


if __name__ == '__main__':
    unittest.main()
