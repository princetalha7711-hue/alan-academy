PROJECT_TESTS = r'''
import numpy as np
hr = np.array([[72, 80, 95, 88], [110, 125, 131, 118], [64, 66, 70, 61]])
orig = hr.copy()
assert np.allclose(hourly_average(hr), [82.0, 90.3, 98.7, 89.0]), "hourly_average: one value per column, rounded to 1 decimal"
assert patient_peak(hr).tolist() == [95, 131, 70], "patient_peak: the highest value in each row"
assert int(alerts(hr)) == 2 and int(alerts(hr, 100)) == 4, "alerts counts readings above the limit"
assert int(worst_patient(hr)) == 1, "worst_patient: row 1 has the highest average"
assert np.allclose(normalise(hr)[0], [-11.8, -3.8, 11.2, 4.2]), "normalise: each row minus its own average"
assert np.array_equal(hr, orig), "do not change hr"
'''
STARTER = r'''import numpy as np

def hourly_average(hr):
    pass

def patient_peak(hr):
    pass

def alerts(hr, limit=120):
    pass

def worst_patient(hr):
    pass

def normalise(hr):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
