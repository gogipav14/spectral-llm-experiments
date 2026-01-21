"""Test formula evaluation."""

from synthetic_logic import PropositionalFormula

# Test cases that should be tautologies
test_cases = [
    ("B | ~B", "Law of excluded middle"),
    ("B <-> ~~B", "Double negation"),
    ("(A -> B) <-> (~B -> ~A)", "Contrapositive"),
    ("~(A & B) <-> (~A | ~B)", "De Morgan's law"),
    ("(A -> B) <-> (~A | B)", "Material implication"),
]

for formula, name in test_cases:
    print(f"\nTesting: {name}")
    print(f"Formula: {formula}")

    # Test all variable assignments
    variables = set(c for c in formula if c.isupper())
    n = len(variables)

    if n == 0:
        n = 1
        variables = ['B']

    variables = sorted(list(variables))

    is_tautology = True
    for i in range(2**n):
        assignment = {}
        for j, var in enumerate(variables):
            assignment[var] = bool((i >> j) & 1)

        result = PropositionalFormula.evaluate(formula, assignment)
        if not result:
            is_tautology = False
            print(f"  Failed for {assignment}: {result}")
            break

    if is_tautology:
        print(f"  ✓ Verified as tautology")
    else:
        print(f"  ✗ NOT a tautology!")
