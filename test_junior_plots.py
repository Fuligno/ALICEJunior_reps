"""Run with python -m unittest -v test_junior_plots.py."""
from datetime import date
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import pandas as pd
from JuniorPlotSuite import load_inputs, snapshot, summary, continent_summary, category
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
