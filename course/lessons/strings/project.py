PROJECT_TESTS = r'''
assert clean_name("  ayesha   KHAN ") == "Ayesha Khan", "clean_name: strip, squeeze spaces, capitalise words"
assert parse_line("  ayesha khan | METFORMIN  500mg | 2 ") == ("Ayesha Khan", "metformin 500mg", 2), "parse_line gives (name, medicine, boxes)"
assert parse_line("bilal|Insulin|10") == ("Bilal", "insulin", 10), "parse_line works without spaces too"
assert label("Ayesha Khan", "metformin 500mg", 2) == "Ayesha Khan: metformin 500mg x2", "label format: 'Name: medicine xN'"
assert initials("Ayesha Khan") == "A.K." and initials("chen") == "C." and initials("farah  b siddiqui") == "F.B.S.", "initials: capital first letters with dots"
lines = ["Fever since Monday", "no fever today", "cough", "FEVER again"]
assert mentions(lines, "fever") == 3 and mentions(lines, "Cough") == 1 and mentions(lines, "rash") == 0, "mentions ignores case"
'''
STARTER = r'''def clean_name(name):
    pass

def parse_line(line):
    pass

def label(name, medicine, boxes):
    pass

def initials(name):
    pass

def mentions(lines, word):
    pass
'''
if __name__ == '__main__':
    from answers import REFERENCE
    ns = {}; exec(REFERENCE, ns); exec(PROJECT_TESTS, ns); print('project reference passes')
    ns = {}
    try: exec(STARTER, ns); exec(PROJECT_TESTS, ns); print('BAD: starter passes')
    except Exception as e: print('starter fails:', type(e).__name__)
