"""Save the rotation control and supplemental verification evidence."""
from rotation_grade import check
from pathlib import Path
from evidence import pack
assert len(check()['records'])==6
pack('rotations', [*Path('out/spectrum').glob('*'),*Path('fit/spectrum').glob('*'),'SPECTRUM.md','rotate_control.py','rotation_grade.py','rotation_test.py','rotation5.log','grades/geometry.csv','projected_geometry.py'])
pack('fresh_cache', [*Path('fit/base').glob('*'),'grades/training_steps.csv','grades/training_selection.csv','fit/prefix_audit.json','fit/linear_audit.json','fit/environment.json','mc/summary/audit.json','mc/summary/positions.csv','mc/summary/ordering.csv','mc/summary/calibration.csv','mc/summary/calibration_samples.npz','choice_analysis.py','answers/proof.json','verify_mc5.log','answers5.log'])
