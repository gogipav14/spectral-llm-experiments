"""
Synthetic Logic Dataset Generation for M₁ (Logic Mother Layer)

Generates tautologies, contradictions, and valid/invalid inferences using:
1. Template-based propositional logic
2. SAT solver verification (via python-sat or basic boolean evaluation)

This provides unlimited, perfectly-labeled training data for logical reasoning.
"""

import random
import itertools
from typing import List, Tuple, Dict
import numpy as np


class PropositionalFormula:
    """Represents a propositional logic formula."""

    @staticmethod
    def to_text(formula: str) -> str:
        """Convert symbolic formula to natural language."""
        replacements = {
            '~': 'not ',
            '&': ' and ',
            '|': ' or ',
            '->': ' implies ',
            '<->': ' if and only if ',
            '(': '(',
            ')': ')',
        }

        text = formula
        for symbol, word in replacements.items():
            text = text.replace(symbol, word)

        return text

    @staticmethod
    def evaluate(formula: str, assignment: Dict[str, bool]) -> bool:
        """Evaluate a propositional formula given variable assignments."""
        # Replace variables with their truth values
        expr = formula
        for var, val in assignment.items():
            # Use word boundaries to avoid partial replacements
            import re
            expr = re.sub(r'\b' + re.escape(var) + r'\b', str(val), expr)

        # Helper function to find matching parenthesis
        def find_matching_paren(s, start):
            count = 1
            for i in range(start + 1, len(s)):
                if s[i] == '(':
                    count += 1
                elif s[i] == ')':
                    count -= 1
                    if count == 0:
                        return i
            return -1

        # Replace operators level by level, innermost first
        # This is safer than trying to do regex matching

        # First: replace ~, &, |
        expr = expr.replace('~', ' not ')
        expr = expr.replace('&', ' and ')
        expr = expr.replace('|', ' or ')

        # Now handle -> and <-> by finding them and their operands carefully
        # Process from innermost to outermost

        max_iterations = 100
        iteration = 0

        while ('<->' in expr or '->' in expr) and iteration < max_iterations:
            iteration += 1

            # Find the first <-> or ->
            bicond_pos = expr.find('<->')
            impl_pos = expr.find('->')

            # Choose which one to process (prefer <-> since it's longer)
            if bicond_pos >= 0 and (impl_pos < 0 or bicond_pos < impl_pos):
                # Process biconditional
                op_pos = bicond_pos
                op_len = 3
                is_bicond = True
            elif impl_pos >= 0:
                # Make sure it's not part of <->
                if impl_pos > 0 and expr[impl_pos-1] == '<':
                    # This is part of <->, skip it by going to next ->
                    impl_pos = expr.find('->', impl_pos + 2)
                    if impl_pos < 0:
                        break

                op_pos = impl_pos
                op_len = 2
                is_bicond = False
            else:
                break

            # Find left operand (work backwards from op_pos)
            left_start = 0
            left_end = op_pos
            # Skip whitespace before operator
            while left_end > 0 and expr[left_end-1].isspace():
                left_end -= 1

            # If ends with ), find matching (
            if left_end > 0 and expr[left_end-1] == ')':
                paren_end = left_end - 1
                # Find matching (
                count = 1
                i = paren_end - 1
                while i >= 0 and count > 0:
                    if expr[i] == ')':
                        count += 1
                    elif expr[i] == '(':
                        count -= 1
                    i -= 1
                left_start = i + 1
            else:
                # Find the start of the operand (a word or True/False)
                i = left_end - 1
                while i >= 0 and (expr[i].isalnum() or expr[i] == ' '):
                    i -= 1
                left_start = i + 1

            # Find right operand (work forwards from op_pos + op_len)
            right_start = op_pos + op_len
            # Skip whitespace after operator
            while right_start < len(expr) and expr[right_start].isspace():
                right_start += 1

            # If starts with (, find matching )
            if right_start < len(expr) and expr[right_start] == '(':
                paren_start = right_start
                paren_end = find_matching_paren(expr, paren_start)
                if paren_end < 0:
                    break
                right_end = paren_end + 1
            else:
                # Find the end of the operand
                i = right_start
                while i < len(expr) and (expr[i].isalnum() or expr[i] == ' '):
                    i += 1
                right_end = i

            left = expr[left_start:left_end].strip()
            right = expr[right_start:right_end].strip()

            if is_bicond:
                replacement = f"(({left}) == ({right}))"
            else:
                replacement = f"(( not ({left})) or ({right}))"

            expr = expr[:left_start] + replacement + expr[right_end:]

        try:
            result = eval(expr)
            return bool(result)
        except Exception as e:
            return False


class SyntheticLogicGenerator:
    """Generates synthetic logic problems with perfect labels."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.variables = ['A', 'B', 'C', 'D', 'E']

    def generate_tautology(self) -> Tuple[str, str, str]:
        """
        Generate a tautology (always true formula).

        Returns:
            (formula, text, label)
        """
        templates = [
            # Law of excluded middle
            lambda vars: f"{vars[0]} | ~{vars[0]}",
            # Implication reflexivity
            lambda vars: f"{vars[0]} -> {vars[0]}",
            # Double negation
            lambda vars: f"{vars[0]} <-> ~~{vars[0]}",
            # Modus ponens structure (as tautology)
            lambda vars: f"(({vars[0]} & ({vars[0]} -> {vars[1]})) -> {vars[1]})",
            # Disjunctive syllogism
            lambda vars: f"(({vars[0]} | {vars[1]}) & ~{vars[0]}) -> {vars[1]}",
            # Contrapositive
            lambda vars: f"({vars[0]} -> {vars[1]}) <-> (~{vars[1]} -> ~{vars[0]})",
            # De Morgan's law
            lambda vars: f"~({vars[0]} & {vars[1]}) <-> (~{vars[0]} | ~{vars[1]})",
            # Material implication
            lambda vars: f"({vars[0]} -> {vars[1]}) <-> (~{vars[0]} | {vars[1]})",
        ]

        template = self.rng.choice(templates)
        var_sample = self.rng.sample(self.variables, 2)
        formula = template(var_sample)
        text = PropositionalFormula.to_text(formula)

        return formula, text, 'tautology'

    def generate_contradiction(self) -> Tuple[str, str, str]:
        """
        Generate a contradiction (always false formula).

        Returns:
            (formula, text, label)
        """
        templates = [
            # Simple contradiction
            lambda vars: f"{vars[0]} & ~{vars[0]}",
            # Negation of tautology
            lambda vars: f"~({vars[0]} | ~{vars[0]})",
            # Contradictory conjunction
            lambda vars: f"{vars[0]} & {vars[1]} & ~{vars[0]}",
            # False implication
            lambda vars: f"{vars[0]} & ~{vars[0]} & {vars[1]}",
            # Negated reflexivity
            lambda vars: f"~({vars[0]} -> {vars[0]})",
        ]

        template = self.rng.choice(templates)
        var_sample = self.rng.sample(self.variables, 2)
        formula = template(var_sample)
        text = PropositionalFormula.to_text(formula)

        return formula, text, 'contradiction'

    def generate_contingency(self) -> Tuple[str, str, str]:
        """
        Generate a contingent formula (sometimes true, sometimes false).

        Returns:
            (formula, text, label)
        """
        templates = [
            # Simple variable
            lambda vars: f"{vars[0]}",
            # Conjunction
            lambda vars: f"{vars[0]} & {vars[1]}",
            # Disjunction
            lambda vars: f"{vars[0]} | {vars[1]}",
            # Implication
            lambda vars: f"{vars[0]} -> {vars[1]}",
            # Complex
            lambda vars: f"({vars[0]} | {vars[1]}) & {vars[2]}",
            lambda vars: f"({vars[0]} -> {vars[1]}) & {vars[2]}",
        ]

        template = self.rng.choice(templates)
        var_sample = self.rng.sample(self.variables, 3)
        formula = template(var_sample)
        text = PropositionalFormula.to_text(formula)

        return formula, text, 'contingent'

    def verify_tautology(self, formula: str) -> bool:
        """
        Verify if a formula is a tautology by checking all assignments.

        Args:
            formula: Propositional formula string

        Returns:
            True if tautology, False otherwise
        """
        # Extract variables from formula
        variables = set()
        for char in formula:
            if char.isupper():
                variables.add(char)

        variables = sorted(list(variables))
        n = len(variables)

        # Check all 2^n truth assignments
        for i in range(2**n):
            assignment = {}
            for j, var in enumerate(variables):
                assignment[var] = bool((i >> j) & 1)

            try:
                result = PropositionalFormula.evaluate(formula, assignment)
                if not result:
                    return False  # Found a counterexample
            except:
                return False  # Malformed formula

        return True  # All assignments are true

    def verify_contradiction(self, formula: str) -> bool:
        """
        Verify if a formula is a contradiction by checking all assignments.

        Args:
            formula: Propositional formula string

        Returns:
            True if contradiction, False otherwise
        """
        # Extract variables from formula
        variables = set()
        for char in formula:
            if char.isupper():
                variables.add(char)

        variables = sorted(list(variables))
        n = len(variables)

        # Check all 2^n truth assignments
        for i in range(2**n):
            assignment = {}
            for j, var in enumerate(variables):
                assignment[var] = bool((i >> j) & 1)

            try:
                result = PropositionalFormula.evaluate(formula, assignment)
                if result:
                    return False  # Found an assignment that makes it true
            except:
                return False  # Malformed formula

        return True  # All assignments are false

    def verify_contingent(self, formula: str) -> bool:
        """
        Verify if a formula is contingent (sometimes true, sometimes false).

        Args:
            formula: Propositional formula string

        Returns:
            True if contingent, False otherwise
        """
        # Extract variables from formula
        variables = set()
        for char in formula:
            if char.isupper():
                variables.add(char)

        variables = sorted(list(variables))
        n = len(variables)

        found_true = False
        found_false = False

        # Check all 2^n truth assignments
        for i in range(2**n):
            assignment = {}
            for j, var in enumerate(variables):
                assignment[var] = bool((i >> j) & 1)

            try:
                result = PropositionalFormula.evaluate(formula, assignment)
                if result:
                    found_true = True
                else:
                    found_false = True

                if found_true and found_false:
                    return True  # Found both true and false assignments
            except:
                return False  # Malformed formula

        return False  # Either always true or always false

    def generate_dataset(self,
                        num_samples: int,
                        tautology_ratio: float = 0.33,
                        contradiction_ratio: float = 0.33,
                        contingent_ratio: float = 0.34) -> List[Dict[str, str]]:
        """
        Generate a balanced dataset of logic problems.

        Args:
            num_samples: Total number of samples to generate
            tautology_ratio: Proportion of tautologies
            contradiction_ratio: Proportion of contradictions
            contingent_ratio: Proportion of contingent formulas

        Returns:
            List of samples, each with 'formula', 'text', 'label'
        """
        assert abs(tautology_ratio + contradiction_ratio + contingent_ratio - 1.0) < 1e-6

        num_tautologies = int(num_samples * tautology_ratio)
        num_contradictions = int(num_samples * contradiction_ratio)
        num_contingent = num_samples - num_tautologies - num_contradictions

        dataset = []

        # Generate tautologies with verification
        print(f"Generating {num_tautologies} tautologies...")
        verified_count = 0
        attempts = 0
        max_attempts = num_tautologies * 3  # Allow some failures

        while verified_count < num_tautologies and attempts < max_attempts:
            attempts += 1
            formula, text, label = self.generate_tautology()

            # VERIFY the formula is actually a tautology
            if self.verify_tautology(formula):
                dataset.append({
                    'formula': formula,
                    'text': text,
                    'label': label
                })
                verified_count += 1
            else:
                print(f"    Warning: Generated tautology failed verification: {formula}")

        if verified_count < num_tautologies:
            print(f"    Warning: Only generated {verified_count}/{num_tautologies} verified tautologies")

        # Generate contradictions with verification
        print(f"Generating {num_contradictions} contradictions...")
        verified_count = 0
        attempts = 0
        max_attempts = num_contradictions * 3

        while verified_count < num_contradictions and attempts < max_attempts:
            attempts += 1
            formula, text, label = self.generate_contradiction()

            # VERIFY the formula is actually a contradiction
            if self.verify_contradiction(formula):
                dataset.append({
                    'formula': formula,
                    'text': text,
                    'label': label
                })
                verified_count += 1
            else:
                print(f"    Warning: Generated contradiction failed verification: {formula}")

        if verified_count < num_contradictions:
            print(f"    Warning: Only generated {verified_count}/{num_contradictions} verified contradictions")

        # Generate contingent formulas with verification
        print(f"Generating {num_contingent} contingent formulas...")
        verified_count = 0
        attempts = 0
        max_attempts = num_contingent * 3

        while verified_count < num_contingent and attempts < max_attempts:
            attempts += 1
            formula, text, label = self.generate_contingency()

            # VERIFY the formula is actually contingent
            if self.verify_contingent(formula):
                dataset.append({
                    'formula': formula,
                    'text': text,
                    'label': label
                })
                verified_count += 1
            else:
                print(f"    Warning: Generated contingent failed verification: {formula}")

        if verified_count < num_contingent:
            print(f"    Warning: Only generated {verified_count}/{num_contingent} verified contingent formulas")

        # Shuffle dataset
        self.rng.shuffle(dataset)

        return dataset

    def generate_inference_problem(self, valid: bool = True) -> Tuple[str, str, str, str]:
        """
        Generate a logical inference problem.

        Args:
            valid: Whether to generate valid or invalid inference

        Returns:
            (premises, conclusion, text, label)
        """
        if valid:
            # Valid inference patterns
            patterns = [
                # Modus ponens: A, A->B ⊢ B
                lambda vars: (
                    f"{vars[0]}, {vars[0]} -> {vars[1]}",
                    vars[1],
                    f"Given {vars[0]} and {vars[0]} implies {vars[1]}, therefore {vars[1]}"
                ),
                # Modus tollens: ~B, A->B ⊢ ~A
                lambda vars: (
                    f"~{vars[1]}, {vars[0]} -> {vars[1]}",
                    f"~{vars[0]}",
                    f"Given not {vars[1]} and {vars[0]} implies {vars[1]}, therefore not {vars[0]}"
                ),
                # Disjunctive syllogism: A|B, ~A ⊢ B
                lambda vars: (
                    f"{vars[0]} | {vars[1]}, ~{vars[0]}",
                    vars[1],
                    f"Given {vars[0]} or {vars[1]} and not {vars[0]}, therefore {vars[1]}"
                ),
                # Hypothetical syllogism: A->B, B->C ⊢ A->C
                lambda vars: (
                    f"{vars[0]} -> {vars[1]}, {vars[1]} -> {vars[2]}",
                    f"{vars[0]} -> {vars[2]}",
                    f"Given {vars[0]} implies {vars[1]} and {vars[1]} implies {vars[2]}, therefore {vars[0]} implies {vars[2]}"
                ),
            ]
            label = 'valid'
        else:
            # Invalid inference patterns (common fallacies)
            patterns = [
                # Affirming the consequent: A->B, B ⊬ A
                lambda vars: (
                    f"{vars[0]} -> {vars[1]}, {vars[1]}",
                    vars[0],
                    f"Given {vars[0]} implies {vars[1]} and {vars[1]}, concluding {vars[0]} (INVALID)"
                ),
                # Denying the antecedent: A->B, ~A ⊬ ~B
                lambda vars: (
                    f"{vars[0]} -> {vars[1]}, ~{vars[0]}",
                    f"~{vars[1]}",
                    f"Given {vars[0]} implies {vars[1]} and not {vars[0]}, concluding not {vars[1]} (INVALID)"
                ),
            ]
            label = 'invalid'

        pattern = self.rng.choice(patterns)
        var_sample = self.rng.sample(self.variables, 3)
        premises, conclusion, text = pattern(var_sample)

        return premises, conclusion, text, label


if __name__ == "__main__":
    print("=" * 70)
    print("SYNTHETIC LOGIC GENERATION TEST")
    print("=" * 70)
    print()

    generator = SyntheticLogicGenerator(seed=42)

    # Test tautology generation
    print("[1/3] Tautology Examples:")
    print("-" * 70)
    for i in range(5):
        formula, text, label = generator.generate_tautology()
        is_taut = generator.verify_tautology(formula)
        status = "✓" if is_taut else "✗"
        print(f"  {i+1}. {text}")
        print(f"     Formula: {formula}")
        print(f"     Verified: {status} {label}")
        print()

    # Test contradiction generation
    print("[2/3] Contradiction Examples:")
    print("-" * 70)
    for i in range(5):
        formula, text, label = generator.generate_contradiction()
        is_contra = generator.verify_contradiction(formula)
        status = "✓" if is_contra else "✗"
        print(f"  {i+1}. {text}")
        print(f"     Formula: {formula}")
        print(f"     Verified: {status} {label}")
        print()

    # Test inference generation
    print("[3/3] Inference Examples:")
    print("-" * 70)
    for i in range(3):
        premises, conclusion, text, label = generator.generate_inference_problem(valid=True)
        print(f"  {i+1}. {text}")
        print(f"     Premises: {premises}")
        print(f"     Conclusion: {conclusion}")
        print(f"     Label: {label}")
        print()

    for i in range(2):
        premises, conclusion, text, label = generator.generate_inference_problem(valid=False)
        print(f"  {i+4}. {text}")
        print(f"     Premises: {premises}")
        print(f"     Conclusion: {conclusion}")
        print(f"     Label: {label}")
        print()

    # Generate small dataset
    print("=" * 70)
    print("DATASET GENERATION TEST")
    print("=" * 70)
    print()

    dataset = generator.generate_dataset(100)

    print(f"✓ Generated {len(dataset)} samples")
    print(f"  Label distribution:")
    label_counts = {}
    for sample in dataset:
        label = sample['label']
        label_counts[label] = label_counts.get(label, 0) + 1

    for label, count in label_counts.items():
        print(f"    {label}: {count} ({count/len(dataset)*100:.1f}%)")

    print()
    print("Sample entries:")
    for i in range(3):
        sample = dataset[i]
        print(f"  {i+1}. {sample['text']}")
        print(f"     Label: {sample['label']}")
        print()
