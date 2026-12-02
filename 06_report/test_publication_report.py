"""Check model-to-line identity, tail census safeguards and file output on synthetic values."""
import tempfile
import unittest
from pathlib import Path

from build_publication_report import InputError, validate_tails
from manuscript.build_manuscript_figures import MODELS, calibration_series, plot_calibration


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.models = {
            name: {'calibration_bins_5': [
                {'mean_predicted': value / 100, 'observed_fraction': (value + i) / 100}
                for value in range(1, 6)
            ]} for i, (name, _, _) in reversed(list(enumerate(MODELS)))
        }

    def test_figure_identity_independent_of_json_key_order(self):
        lines = list(calibration_series(self.models))
        self.assertEqual([line[0] for line in lines], [model[1] for model in MODELS])
        self.assertEqual([line[3][0] for line in lines], [.01, .02, .03, .04])

    def test_missing_model_is_rejected(self):
        del self.models['LACE']
        with self.assertRaises(ValueError):
            list(calibration_series(self.models))

    def test_calibration_writes_two_images_only(self):
        points = {'main_interior': {k: {'models': self.models} for k in ('readmission', 'mortality')}}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            plot_calibration(points, out)
            self.assertEqual({p.name for p in out.iterdir()},
                             {'Figure2_main_calibration.png', 'Figure2_main_calibration.pdf'})
            self.assertTrue((out / 'Figure2_main_calibration.pdf').read_bytes().startswith(b'%PDF'))

    def test_tail_summary_must_match_evaluated_model_and_counts(self):
        points = {'main_interior': {'readmission': {'status': 'evaluated_oof', 'models': {'LACE': {}},
                                                     'sample': {'indexes': 100, 'events': 10}}}}
        tails = [{'family': 'main_interior', 'outcome': 'readmission', 'model': 'LACE',
                  'n_indexes': 100, 'n_positive_labels': 10, 'at_or_above_threshold': {
                      '0.5': {'n_indexes': 20, 'n_positive_labels': 5},
                      '0.9': {'n_indexes': 4, 'n_positive_labels': 2}}}]
        validate_tails(points, tails)
        with self.assertRaises(InputError):
            validate_tails(points, [])
        with self.assertRaises(InputError):
            validate_tails(points, tails + tails)
        tails[0]['at_or_above_threshold']['0.9']['n_positive_labels'] = 7
        with self.assertRaises(InputError):
            validate_tails(points, tails)


if __name__ == '__main__':
    unittest.main()
