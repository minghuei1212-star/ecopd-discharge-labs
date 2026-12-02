"""Meaningful checks for the newly allowed 11..16-column solver designs."""
import hashlib,json,math,unittest
from pathlib import Path
from portable_lr import fit_predict

def example(width,n=120):
    x=[[math.sin((i+1)*(j+1)*.13)+math.cos((i+3)*(j+2)*.07) for j in range(width)] for i in range(n)]
    y=[int(i%7 in (0,1) or (x[i][0]>.9 and i%3==0)) for i in range(n)]
    return x,y

class ExtendedSolverTests(unittest.TestCase):
    def test_only_feature_guard_and_message_differ_from_frozen_solver(self):
        source=Path(__file__).with_name('portable_lr.py').read_text(encoding='utf-8')
        reverted=source.replace('len(training[0]) <= 16','len(training[0]) <= 10').replace('one to sixteen features','one to ten features')
        provenance=json.loads(Path(__file__).resolve().parents[1].joinpath('02_protocol/solver_provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(hashlib.sha256(reverted.encode()).hexdigest(),provenance['original_sha256'])
    def test_eleven_columns_with_zero_extra_column_match_ten_column_fit(self):
        x,y=example(10);p10,m10=fit_predict(x,y,x,C=1,max_iter=200)
        p11,m11=fit_predict([r+[0.] for r in x],y,[r+[0.] for r in x],C=1,max_iter=200)
        self.assertTrue(m10['converged'] and m11['converged'])
        self.assertLess(max(abs(a-b) for a,b in zip(p10,p11)),1e-11)
        self.assertAlmostEqual(m11['coefficients_standardized'][-1],0.,places=12)
    def test_eleven_nonconstant_columns_satisfy_penalized_score_equations(self):
        x,y=example(11);p,m=fit_predict(x,y,x,C=1,max_iter=200,tol=1e-8)
        self.assertTrue(m['converged']);beta=m['coefficients_standardized']
        z=[[1.]+[(v-a)/s for v,a,s in zip(r,m['means'],m['scales'])] for r in x]
        recomputed=[1/(1+math.exp(-sum(a*b for a,b in zip(r,beta)))) for r in z]
        self.assertLess(max(abs(a-b) for a,b in zip(p,recomputed)),1e-12)
        scores=[sum((p[i]-y[i])*z[i][j] for i in range(len(y)))+(beta[j] if j else 0.) for j in range(12)]
        self.assertLess(max(map(abs,scores)),1e-5)
    def test_validation_values_cannot_change_training_parameters(self):
        x,y=example(11)
        _,a=fit_predict(x,y,[[0.]*11],max_iter=200)
        _,b=fit_predict(x,y,[[1e10]*11,[-1e10]*11],max_iter=200)
        for key in ['coefficients_standardized','medians','means','scales']:self.assertEqual(a[key],b[key])
    def test_sixteen_columns_are_supported(self):
        x,y=example(16);p,m=fit_predict(x,y,x,max_iter=200)
        self.assertTrue(m['converged']);self.assertEqual(len(m['coefficients_standardized']),17)
        self.assertTrue(all(math.isfinite(v) and 0<=v<=1 for v in p))
    def test_seventeen_columns_are_rejected(self):
        x,y=example(17)
        with self.assertRaises(ValueError):fit_predict(x,y,x,max_iter=200)

if __name__=='__main__':unittest.main()
