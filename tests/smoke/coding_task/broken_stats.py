"""Small stats helpers. (Deliberately broken, for the coding-task smoke test.)"""


def mean(values):
    return sum(values) / len(values)


def variance(values):
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / len(values)


def stdev(values):
    return variance(values) ** 0.5


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
