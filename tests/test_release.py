import hashlib
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'tools'))
from runtime import prepare_engine
prepare_engine(REPO/'engines/fixed_memory')
import numpy as np
from model import coefficients,free_variance
from memory_model import transition,linear_variance
from legacy_v3 import _exact_ou_step_and_integral,build_mahbub_de_discrete_cascade
from run_memory import simulate
from analyze_memory import summary


class NumericalChecks(unittest.TestCase):
    def base(self):
        return dict(model='linear',mode='fpt',lam=1.,vac=.2,B0=1.,phi0=1.,end=0.,
                    V0=1e-10,beta=5.,initial='stationary',tau=1.,dt=.01,
                    Nmax=.5,samples=256,seed=12345,history_interval=.1,times=[.5],joint_samples=32)

    def test_exact_linear_semigroup(self):
        c=self.base();F,L=transition(c);G,K=transition(c,.02)
        np.testing.assert_allclose(G,F@F,rtol=0,atol=2e-14)
        np.testing.assert_allclose(K@K.T,F@L@L.T@F.T+L@L.T,rtol=0,atol=2e-14)

    def test_stationary_linear_variance(self):
        c=self.base()
        expected=(c['vac']**2+c['B0']**2/(1+c['lam']*c['tau']))/(2*c['lam'])
        self.assertAlmostEqual(linear_variance(c,50.),expected,places=13)

    def test_exact_ou_integral_moments(self):
        rng=np.random.default_rng(375);n=80000;B=.3;tau=.2;h=.1
        initial=rng.normal(size=n)*B/np.sqrt(2*tau)
        final,kick=_exact_ou_step_and_integral(initial,h,tau,B,rng)
        self.assertLess(abs(np.var(final)/(.5*B*B/tau)-1),.025)
        self.assertLess(abs(np.var(kick)/free_variance(h,B,tau)-1),.025)
        self.assertLess(abs(np.cov(final,kick)[0,1]/(.5*B*B*(1-np.exp(-h/tau)))-1),.04)

    def test_plateau_derivative(self):
        c=dict(model='plateau',V0=1e-10,beta=5.)
        x=np.linspace(1.,6.,40);eps=1e-5
        numerical=(coefficients(x+eps,c)[0]-coefficients(x-eps,c)[0])/(2*eps)
        np.testing.assert_allclose(coefficients(x,c)[2],numerical,rtol=1e-8,atol=1e-10)

    def test_md_discrete_normalization(self):
        tau=.2;B=.01;h=.002
        c=build_mahbub_de_discrete_cascade(2/tau,B,h)
        P=c['stationary_covariance'];L=c['L'];g=c['g']
        np.testing.assert_allclose(P,L@P@L.T+np.outer(g,g),rtol=1e-9,atol=1e-14)
        self.assertAlmostEqual(P[-1,-1]/(B*B/(2*tau)),1.,places=8)
        gain=np.linalg.solve(np.eye(len(g))-L,g)[-1]
        self.assertAlmostEqual(h*gain**2/(B*B),1.,places=10)

    def test_restart_preserves_first_passage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);c=self.base()
            simulate(c,p/'full');simulate(c,p/'restart',stop_after=17);simulate(c,p/'restart')
            with (p/'full/result.pkl').open('rb') as f:a=pickle.load(f)
            with (p/'restart/result.pkl').open('rb') as f:b=pickle.load(f)
            for key in ['x','eta','hit','eta_hit']:
                np.testing.assert_array_equal(a[key],b[key])

    def test_administrative_censoring(self):
        s=summary(np.array([1.,2.,3.,3.]),np.array([True,True,False,False]),3.)
        self.assertEqual(s['rmst'],2.25)
        self.assertEqual(s['q0.5'],2.)
        self.assertTrue(np.isnan(s['q0.9']))
        self.assertTrue(np.isnan(s['mean_T']))


class ProvenanceChecks(unittest.TestCase):
    def test_frozen_engine_bytes(self):
        identity=json.loads((REPO/'provenance/engine_identity.json').read_text())
        for r in identity['matches']:
            self.assertEqual(hashlib.sha256((REPO/r['path']).read_bytes()).hexdigest(),r['release_sha256'])
            if r['archived_sha256'] is not None:self.assertEqual(r['release_sha256'],r['archived_sha256'])

    def test_paper_fingerprints_and_tail_identity(self):
        registry=json.loads((REPO/'configs/paper/index.json').read_text())
        reference=json.loads((REPO/'provenance/paper_job_fingerprints.json').read_text())
        expected={(r['campaign'],r['job']):r['expected_fingerprint'] for r in reference}
        count=0
        for name,spec in registry.items():
            root=REPO/spec['engine'];cfg=REPO/spec['config_directory']
            files=(['tail_run.py','tail_common.py','model.py','legacy_v3.py'] if spec['kind']=='tails' else
                   ['run_memory.py','memory_model.py','model.py','legacy_v3.py','run.py'] if spec['kind']=='memory' else
                   ['run.py','model.py','legacy_v3.py'])
            digest=hashlib.sha256(b''.join((root/f).read_bytes() for f in files)).hexdigest()
            if spec['kind']=='tails':
                c=json.loads((cfg/'campaign.json').read_text())
                self.assertEqual(digest,c['engine_hash'])
                payload={k:v for k,v in c.items() if k!='campaign_id'}
                self.assertEqual(hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),c['campaign_id'])
            else:
                for i,c in enumerate(json.loads((cfg/'manifest.json').read_text())):
                    fp=hashlib.sha256((json.dumps(c,sort_keys=True)+digest).encode()).hexdigest()
                    self.assertEqual(fp,expected[name,i]);count+=1
        self.assertEqual(count,692)


if __name__=='__main__':unittest.main()
