PROJECT_TESTS = r'''
a, b, c = Patient("P01", "Ayesha", 34), Patient("P02", "Bilal", 71), Patient("P03", "Chen", 58)
assert repr(a) == "Patient('P01', 'Ayesha')", "repr should be Patient('P01', 'Ayesha')"
assert Patient("P01", "Ayesha Khan", 35) == a and a != b, "patients are equal when their pid is the same"
w = Ward("B2", 2)
assert len(w) == 0 and w.free_beds() == 2 and w.oldest() is None, "a new ward is empty"
assert w.admit(a) is True and w.admit(Patient("P01", "Ayesha", 34)) is False, "the same patient cannot be admitted twice"
assert w.admit(b) is True and w.admit(c) is False, "a full ward refuses patients"
assert len(w) == 2 and w.free_beds() == 0 and w.oldest() == b, "len, free_beds and oldest"
assert w.discharge("P01") == a and w.discharge("P09") is None and len(w) == 1, "discharge returns the patient, or None"
assert w.admit(c) and w.free_beds() == 0, "a discharged bed can be used again"
w2 = Ward("A1", 5)
assert len(w2) == 0, "each ward has its own patient list"
'''
STARTER = r'''class Patient:
    def __init__(self, pid, name, age):
        pass


class Ward:
    def __init__(self, name, beds):
        pass

    def admit(self, patient):
        pass

    def discharge(self, pid):
        pass

    def free_beds(self):
        pass

    def oldest(self):
        pass

    def __len__(self):
        return 0
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
