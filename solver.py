import argparse
import ast
import json
import operator
import re
import time
from fractions import Fraction
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "qwen2.5:3b"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
PROBLEMS_FILE = Path(__file__).with_name("problems.json")
MAX_EXPRESSION_LENGTH = 200


FORMULATE_PROBLEM = """Turn the word problem into a short plan of equations or
arithmetic assignments with named quantities. Include the given values and
show how each intermediate quantity depends on them. Preserve the order of
events and what each percentage applies to. In target, state what quantity and
unit the question asks for. Leave the calculation to the solver. If the checker
gave feedback, revise the plan.
"""

SOLVE_PROBLEM = """Turn the proposal's plan into one expression to send to a
calculator. Substitute the named quantities with their numeric values or
expressions. Isolate the requested quantity first if the plan gives an equation
with an unknown. Use only decimal or integer literals, parentheses, and +, -, *,
or /. Omit currency symbols and unit labels. Express percentages as decimals
or fractions. Include any necessary unit conversion. If given a previous
calculation error, fix the expression so the calculator can evaluate it.
"""

REPAIR_EXPRESSION = """The calculator rejected the solver's expression. Read
the original problem and rebuild the calculation for the requested quantity.
Resolve any unknowns and substitute the given numbers before returning the
expression. Return a single expression containing only numbers, parentheses,
and the operators +, -, *, /, or **. Leave out variable names, equals signs,
units, and explanatory text.
"""

CHECK_PROBLEM = """Review the solver's expression and result against the original
word problem. Return decision "accept" if the calculation answers the question.
Accept equivalent ways of writing the same calculation. For accept, leave
expression empty and briefly explain what the calculation gets right in reason.
Return decision "correct" if you find a specific mistake or the calculator
could not produce a result. In reason, identify the mistake and the relevant
part of the problem. In expression, give a complete replacement expression
using only decimal or integer literals, parentheses, and +, -, *, or /.
"""

DIRECT = """Solve the word problem directly. Return the final numerical answer
as a decimal, integer, or fraction string, without units or other text.
"""

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

DECIMAL = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
DOLLAR_PREFIX = re.compile(r"(?<![\w.])\$(?=[0-9]|\.[0-9])")
NUMERIC_ANSWER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+|[0-9]+/[0-9]+)")


def integer_power(base, exponent):
    if exponent.denominator != 1 or abs(exponent) > 100:
        raise ValueError("Use an integer exponent between -100 and 100.")
    power = int(exponent)
    base_bits = max(base.numerator.bit_length(), base.denominator.bit_length())
    if base_bits * abs(power) > 4096:
        raise ValueError("The power is too large to calculate.")
    return base ** power


def calculate(expression):
    expression = expression.strip()
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Supply one arithmetic expression of up to {MAX_EXPRESSION_LENGTH} characters.")
    expression = DOLLAR_PREFIX.sub("", expression).replace("^", "**")
    tree = ast.parse(expression, mode="eval")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expression, node)
            if DECIMAL.fullmatch(literal):
                return Fraction(literal)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return integer_power(evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](evaluate(node.operand))
        raise ValueError("Use numbers, parentheses, and +, -, *, /, or **.")

    return evaluate(tree.body)


def close_outer_parentheses(expression):
    unclosed = []
    for index, character in enumerate(expression):
        if character == "(":
            unclosed.append(index)
        elif character == ")":
            if not unclosed:
                return expression
            unclosed.pop()

    if unclosed == list(range(len(unclosed))):
        return expression + ")" * len(unclosed)
    return expression


def run_calculator(expression):
    expression = expression.strip()
    if len(expression) <= MAX_EXPRESSION_LENGTH:
        expression = close_outer_parentheses(expression)
    result = {"expression": expression}
    try:
        result["answer"] = str(calculate(expression))
    except (SyntaxError, ValueError, ZeroDivisionError) as error:
        result["error"] = str(error)
    return result


def ask_ollama(instruction, context, *fields):
    schema = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in fields},
        "required": list(fields),
        "additionalProperties": False,
    }
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": f"{instruction}\nReturn JSON matching {json.dumps(schema)}"},
            {"role": "user", "content": json.dumps(context)},
        ],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0},
    }

    request = Request(OLLAMA_CHAT_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    
    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(json.load(response)["message"]["content"])
        if any(not isinstance(result[name], str) for name in fields):
            raise ValueError("wrong field type")
    except HTTPError as error:
        detail = error.read(512).decode(errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Ollama did not respond. Check that the Ollama app is open. ({error})") from error
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"The model returned malformed JSON for fields {', '.join(fields)}.") from error
    return result


def solve(problem):
    proposal = ask_ollama(FORMULATE_PROBLEM, {"problem": problem}, "plan", "target")
    solver_context = {"proposal": proposal, "feedback": ""}
    tool_request = ask_ollama(SOLVE_PROBLEM, solver_context, "expression")
    solution = run_calculator(tool_request["expression"])
    previous_calculation = None
    if "error" in solution:
        previous_calculation = solution
        repair = ask_ollama(
            REPAIR_EXPRESSION,
            {"problem": problem, "proposal": proposal, "previous_calculation": previous_calculation},
            "expression",
        )
        solution = run_calculator(repair["expression"])

    first_answer = solution.get("answer")
    review = ask_ollama(
        CHECK_PROBLEM,
        {"problem": problem, "calculation": solution},
        "decision", "reason", "expression",
    )
    correction = None
    final_answer = first_answer
    if review["decision"].strip().lower() == "correct":
        if review["reason"].strip():
            correction = run_calculator(review["expression"])
        else:
            correction = {"expression": review["expression"], "error": "The checker gave no reason for the change."}
        final_answer = correction.get("answer", first_answer)

    return {
        "problem": problem,
        "proposal": proposal,
        "solution": solution,
        "previous_calculation": previous_calculation,
        "review": review,
        "correction": correction,
        "first_answer": first_answer,
        "final_answer": final_answer,
    }


def display(result):
    print(result["problem"])
    proposal, solution, review = (result[key] for key in ("proposal", "solution", "review"))
    print(f"\n  Formulator   {proposal['plan']}  (Target: {proposal['target']})")
    previous = result["previous_calculation"]
    if previous is not None:
        print(f"  Solver error {previous['expression']} → {previous['error']}")
    print(f"  Solver       {solution['expression']} → {solution.get('answer', solution.get('error'))}")
    print(f"  Checker      {review['decision']}. {review['reason']}")
    correction = result["correction"]
    if correction is not None:
        print(f"  Correction   {correction['expression']} → {correction.get('answer', correction.get('error'))}")
        first_answer = result["first_answer"]
        if first_answer is not None and "error" in correction:
            print("  Kept the solver's answer.")
        elif first_answer is not None and correction.get("answer") == first_answer:
            print("  The replacement gives the same numeric answer.")

    answer = result["final_answer"]
    if answer is None:
        print("\nNo numeric answer. See the attempted expressions above.")
    else:
        value = Fraction(answer)
        display_answer = answer
        if value.denominator > 1:
            display_answer = f"{answer} (approximately {float(value):.8g})"
        print(f"\nFinal answer   {display_answer}")


def is_correct(answer, expected):
    if not isinstance(answer, str):
        return False
    answer = answer.strip()
    if len(answer) > 200 or not NUMERIC_ANSWER.fullmatch(answer):
        return False
    try:
        return Fraction(answer) == Fraction(expected)
    except ZeroDivisionError:
        return False


def evaluate_cases():
    cases = json.loads(PROBLEMS_FILE.read_text(encoding="utf-8"))
    direct_correct = initial_correct = reviewed_correct = 0
    fixed = regressed = unanswered = 0
    started = time.monotonic()
    print(f"{'Case':24} {'Expected':>10} {'Direct':>10} {'Before check':>12} {'After check':>12}", flush=True)
    for case in cases:
        expected = case["answer"]
        direct = ask_ollama(DIRECT, {"problem": case["problem"]}, "answer")["answer"]
        result = solve(case["problem"])
        first, final = result["first_answer"], result["final_answer"]
        first_ok, final_ok = is_correct(first, expected), is_correct(final, expected)
        direct_correct += is_correct(direct, expected)
        initial_correct += first_ok
        reviewed_correct += final_ok
        fixed += not first_ok and final_ok
        regressed += first_ok and not final_ok
        unanswered += final is None
        before_check = first if first is not None else "calc error"
        after_check = final if final is not None else "-"
        print(f"{case['id']:24} {expected:>10} {direct:>10} {before_check:>12} {after_check:>12}", flush=True)

    print(f"\nDirect model                     {direct_correct}/{len(cases)}")
    print(f"Formulator + solver              {initial_correct}/{len(cases)}")
    print(f"Formulator + solver + checker    {reviewed_correct}/{len(cases)}")
    print(f"Checker results   {fixed} fixed, {regressed} introduced, {unanswered} unanswered.")


def main():
    parser = argparse.ArgumentParser(description="Solve arithmetic word problems and review the result.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--problem", help="A single word problem to solve.")
    action.add_argument("--evaluate", action="store_true", help="Score the problems in problems.json.")
    args = parser.parse_args()

    try:
        if args.evaluate:
            evaluate_cases()
        else:
            display(solve(args.problem))
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
