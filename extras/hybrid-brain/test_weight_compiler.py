#!/usr/bin/env python3
"""Weight Compiler v1 proof: spec -> weights -> exact held-out verify.
Prottek spec sudhu description, haate sajano weight ektao na."""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from weight_compiler import compile_spec, verify, random_cases

SPECS = {
 'arith3': """
   input a: int[0,999]
   input b: int[0,999]
   output sum = a + b
   output diff = a - b
   output prod = a * b
   output big = max(a, b)
   output small = min(a, b)
 """,
 'formula': """
   input price: int[0,10000]
   input pct: int[0,100]
   input w: int[0,500]
   input h: int[0,500]
   output discount = price * pct / 100
   output area = w * h
   output perimeter = 2 * (w + h)
 """,
 'divmod': """
   input a: int[0,9999]
   output q7 = a // 7
   output r7 = a % 7
   output q60 = a // 60
   output r60 = a % 60
 """,
 'grade_tax': """
   input marks: int[0,100]
   input income: int[0,100000]
   output grade = select(marks >= 80, 5, select(marks >= 60, 4,
                  select(marks >= 40, 3, 0)))
   output tax = select(income <= 30000, 0,
                select(income <= 60000, (income - 30000) / 10,
                       3000 + (income - 60000) / 5))
 """,
 'sort3': """
   input a: int[-100,100]
   input b: int[-100,100]
   input c: int[-100,100]
   let lo = min(a, min(b, c))
   let hi = max(a, max(b, c))
   output s0 = lo
   output s1 = a + b + c - lo - hi
   output s2 = hi
 """,
 'date_leap': """
   input year: int[1600,2400]
   input month: int[1,12]
   let leap = select(year % 400 == 0, 1,
              select(year % 100 == 0, 0, select(year % 4 == 0, 1, 0)))
   output is_leap = leap
   output feb_days = 28 + leap
   output is_feb = select(month == 2, 1, 0)
 """,
 'string8': """
   input s: char[8]
   output u0 = select(s0 >= 97, select(s0 <= 122, s0 - 32, s0), s0)
   output u1 = select(s1 >= 97, select(s1 <= 122, s1 - 32, s1), s1)
   output u2 = select(s2 >= 97, select(s2 <= 122, s2 - 32, s2), s2)
   output u3 = select(s3 >= 97, select(s3 <= 122, s3 - 32, s3), s3)
   output r0 = s7
   output r1 = s6
   output r2 = s5
   output r3 = s4
   output vowels = select(s0 == 97, 1, 0) + select(s1 == 101, 1, 0)
                 + select(s2 == 105, 1, 0) + select(s3 == 111, 1, 0)
 """,
 'clamp_abs': """
   input x: int[-1000,1000]
   output a = abs(x)
   output c = clamp(x, -100, 100)
   output sign = select(x > 0, 1, select(x < 0, -1, 0))
 """,
 'algebra': """
   input a: int[1,50]
   input b: int[-100,100]
   input c: int[-100,100]
   output root_num = c - b
   output check = a * (c - b) + b * a
   output disc = b * b - 4 * a * c
 """,
 'logic': """
   input a: int[0,1]
   input b: int[0,1]
   input c: int[0,1]
   output and_ab = a * b
   output or_ab = select(a + b >= 1, 1, 0)
   output xor_ab = select(a == b, 0, 1)
   output majority = select(a + b + c >= 2, 1, 0)
 """,
}

def main():
    results = []
    for name, spec in SPECS.items():
        net, parser = compile_spec(spec, name)
        cases = random_cases(net, 400, seed=999)  # held-out seed
        ok, total, bad = verify(net, parser, cases)
        results.append((name, ok, total, net['units'],
                        net['nonzero_weights'], net['dense_slots']))
        print(f"{name:12s} {ok}/{total} exact  units={net['units']:5d} "
              f"nonzero={net['nonzero_weights']:6d} dense={net['dense_slots']:7d}")
        assert ok == total, (name, bad)

    # exhaustive choto spec
    net, parser = compile_spec(SPECS['logic'], 'logic')
    cases = [list(c) for c in itertools.product([0, 1], repeat=3)]
    ok, total, _ = verify(net, parser, cases)
    print(f"logic exhaustive {ok}/{total}")
    assert ok == total

    # honest refuse: variable divisor
    try:
        compile_spec("input a: int[0,100]\ninput b: int[1,100]\noutput q = a // b")
        print("REFUSE FAIL: var divisor compile hoye gelo"); sys.exit(1)
    except ValueError as e:
        print(f"honest refuse var-divisor: {e}")

    # compiled cartridge save + reload verify
    net, parser = compile_spec(SPECS['arith3'], 'arith3')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       '..', 'weight-editor-experiments',
                       'weight-compiler-arith3.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(net, f)
    net2 = json.load(open(out))
    ok, total, _ = verify(net2, parser, random_cases(net2, 200, seed=4242))
    print(f"cartridge reload {ok}/{total} exact, file {os.path.getsize(out)} bytes")
    assert ok == total
    print("ALL PASS")
    return results

if __name__ == '__main__':
    main()
