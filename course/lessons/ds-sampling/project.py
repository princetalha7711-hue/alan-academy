PROJECT_TESTS = r'''
assert binom_pmf(2, 5, 0.2) == 0.2048, "C(5, 2) x 0.2^2 x 0.8^3"
assert binom_pmf(0, 10, 0.5) == 0.001, "0.5^10 rounded to 4"
assert ci_mean([25, 28, 30, 32, 35]) == (26.66, 33.34), "30 +- 1.96 x 3.808 / sqrt(5)"
assert ci_mean([25, 28, 30, 32, 35], z=1) == (28.3, 31.7), "z can be changed"
assert ci_prop(1550, 5000) == (0.297, 0.323), "Wald interval"
assert ci_prop(50, 100) == (0.402, 0.598), "p = 0.5"
assert n_needed(0.03) == 1068, "1067.1 rounds up"
assert n_needed(0.05, p=0.1) == 139, "a known p needs fewer"
lo, hi = boot_median([2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 12, 15, 21, 30], 2000, 7)
assert lo <= 5.5 <= hi, "the interval should contain the sample median"
assert (lo, hi) == boot_median([2, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8, 9, 12, 15, 21, 30], 2000, 7), "same seed, same answer"
import random, statistics
rnd = random.Random(3); xs = [1, 2, 3, 4, 10]
meds = sorted(statistics.median(rnd.choices(xs, k=5)) for _ in range(400))
assert boot_median(xs, 400, 3) == (meds[10], meds[389]), "follow the method exactly"
'''
STARTER = r'''import math
import random
import statistics

def binom_pmf(k, n, p):
    pass

def ci_mean(xs, z=1.96):
    pass

def ci_prop(k, n, z=1.96):
    pass

def n_needed(margin, p=0.5, z=1.96):
    pass

def boot_median(xs, reps, seed):
    pass
'''
