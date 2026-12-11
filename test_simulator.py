import unittest
import numpy as np
from simulator import Arena,rule
class TestSimulator(unittest.TestCase):
    def test_observation_and_reproducibility(self):
        a=Arena(8,42,'combined50'); b=Arena(8,42,'combined50'); np.testing.assert_array_equal(a.observe(),b.observe()); self.assertEqual(a.observe().shape,(8,18)); self.assertTrue(np.isfinite(a.observe()).all()); self.assertTrue(np.all(np.linalg.norm(a.goal-a.pos,axis=1)>=2))
        for _ in range(30):
            oa,ra,da,xa=a.step(np.ones(8,int)); ob,rb,db,xb=b.step(np.ones(8,int)); np.testing.assert_array_equal(oa,ob); np.testing.assert_array_equal(ra,rb); np.testing.assert_array_equal(xa,xb)
    def test_terminal_events(self):
        a=Arena(3,3,'clean'); a.goal[0]=a.pos[0]; a.centers[1,0]=a.pos[1]; a.rad[1,0]=.3; a.t[2]=299
        _,r,d,o=a.step(np.zeros(3,int)); np.testing.assert_array_equal(o,[1,2,3]); self.assertTrue(d.all()); self.assertTrue(r[0]>0 and r[1]<-70 and r[2]<-10)
    def test_rule_actions(self):
        o=np.ones((3,18)); o[:,16:]=0; o[1,15]=.5; o[2,15]=.1; np.testing.assert_array_equal(rule(o,(.45,.75,.35,.65)),[2,1,0])
if __name__=='__main__': unittest.main()
