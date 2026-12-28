#!/usr/bin/env python3
"""Weight Compiler v1: spec -> exact weight network, no hand-sajano weights.

Boss direction: world-level breakthrough hote hole haate circuit sajano
cholbe na -- spec/algorithm description theke AUTOMATIC weight compile
hote hobe. Ei compiler setai kore:

  spec text (DSL) -> AST -> range analysis -> layer scheduling
  -> weight matrices (gated / ReLU / linear) -> exact verification

Network primitive (student MLP er motoi):
  gated unit : (w.x + b1) * (v.x + b2)     -- multiplication
  relu unit  : ReLU(w.x + b)               -- step / abs / compare
  linear out : W.x + b                     -- output digits/values

Exact integer step:  step_t(x) = ReLU(x-t+1) - ReLU(x-t) = 1 iff x>=t
(integer x). floor(x/k) = sum of steps at t=k,2k,... Range analysis
decide kore koto threshold lagbe -- compiler nije hisab kore, manush na.

Spec language example:
    input a: int[0, 999]
    input b: int[0, 999]
    let s = a + b
    output sum = s
    output prod = a * b
    output big = select(a >= b, a, b)
    repeat 10 { let t = a % b ... }   -- bounded loop unroll

String: input s: char[8]  -> s0..s7 char code, upper()/reverse output.
"""
import json
import math
import os
import random
import re

# ---------------------------------------------------------------- AST
# node = tuple: ('const',v) ('var',name) ('bin',op,l,r)
#               ('call',fn,[args]) ('select',c,a,b)

def C(v): return ('const', float(v))
def V(n): return ('var', n)
def BIN(op, l, r): return ('bin', op, l, r)
def CALL(fn, *args): return ('call', fn, list(args))
def SEL(c, a, b): return ('select', c, a, b)

# ---------------------------------------------------------------- parser
TOKEN_RE = re.compile(r'\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(==|!=|>=|<=|//|[+\-*/%<>(){}\[\],:=]))')

def tokenize(text):
    toks, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1; continue
        if text.startswith('--', i) or text[i] == '#':
            j = text.find('\n', i); i = len(text) if j < 0 else j; continue
        m = TOKEN_RE.match(text, i)
        if not m:
            raise SyntaxError(f'bad char {text[i]!r} at {i}')
        i = m.end()
        num, name, sym = m.groups()
        toks.append(('num', float(num)) if num else ('name', name) if name else ('sym', sym))
    toks.append(('eof', None))
    return toks

class Parser:
    def __init__(self, text):
        self.toks = tokenize(text); self.i = 0
        self.inputs = []          # (name, lo, hi)  char inputs expanded
        self.char_inputs = {}     # name -> length
        self.env = {}             # name -> AST
        self.outputs = []         # (name, AST)

    def peek(self): return self.toks[self.i]
    def next(self):
        t = self.toks[self.i]; self.i += 1; return t
    def expect(self, sym):
        t = self.next()
        if t != ('sym', sym):
            raise SyntaxError(f'expected {sym!r} got {t}')
    def accept(self, sym):
        if self.peek() == ('sym', sym):
            self.i += 1; return True
        return False

    def parse(self):
        while self.peek()[0] != 'eof':
            self.statement()
        return self

    def statement(self):
        kind, val = self.peek()
        if (kind, val) == ('name', 'input'):
            self.next(); name = self.next()[1]; self.expect(':')
            typ = self.next()[1]
            if typ == 'int':
                self.expect('['); lo = self.signed_num(); self.expect(',')
                hi = self.signed_num(); self.expect(']')
                self.inputs.append((name, lo, hi)); self.env[name] = V(name)
            elif typ == 'char':
                self.expect('['); n = int(self.next()[1]); self.expect(']')
                self.char_inputs[name] = n
                for k in range(n):
                    self.inputs.append((f'{name}{k}', 0, 127))
                    self.env[f'{name}{k}'] = V(f'{name}{k}')
            else:
                raise SyntaxError(f'unknown type {typ}')
        elif (kind, val) == ('name', 'let'):
            self.next(); name = self.next()[1]; self.expect('=')
            self.env[name] = self.expr()
        elif (kind, val) == ('name', 'output'):
            self.next(); name = self.next()[1]; self.expect('=')
            self.outputs.append((name, self.expr()))
        elif (kind, val) == ('name', 'repeat'):
            self.next(); count = int(self.next()[1]); self.expect('{')
            start = self.i; depth = 1
            while depth:
                t = self.next()
                if t == ('sym', '{'): depth += 1
                elif t == ('sym', '}'): depth -= 1
                if t[0] == 'eof': raise SyntaxError('unclosed repeat')
            body = self.toks[start:self.i - 1]
            for _ in range(count):
                sub = Parser.__new__(Parser)
                sub.toks = body + [('eof', None)]; sub.i = 0
                sub.inputs = self.inputs; sub.char_inputs = self.char_inputs
                sub.env = self.env; sub.outputs = self.outputs
                while sub.peek()[0] != 'eof':
                    sub.statement()
        else:
            raise SyntaxError(f'bad statement start {self.peek()}')

    def signed_num(self):
        sign = -1 if self.accept('-') else 1
        return sign * self.next()[1]

    def expr(self):  # comparison level
        node = self.additive()
        while self.peek()[0] == 'sym' and self.peek()[1] in ('>=', '<=', '>', '<', '==', '!='):
            op = self.next()[1]; node = BIN(op, node, self.additive())
        return node

    def additive(self):
        node = self.term()
        while self.peek() in (('sym', '+'), ('sym', '-')):
            op = self.next()[1]; node = BIN(op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek()[0] == 'sym' and self.peek()[1] in ('*', '//', '%', '/'):
            op = self.next()[1]; node = BIN(op, node, self.factor())
        return node

    def factor(self):
        if self.accept('-'):
            return BIN('-', C(0), self.factor())
        t = self.next()
        if t[0] == 'num':
            return C(t[1])
        if t == ('sym', '('):
            node = self.expr(); self.expect(')'); return node
        if t[0] == 'name':
            name = t[1]
            if self.accept('('):
                args = []
                if not self.accept(')'):
                    args.append(self.expr())
                    while self.accept(','):
                        args.append(self.expr())
                    self.expect(')')
                if name == 'select':
                    return SEL(args[0], args[1], args[2])
                return CALL(name, *args)
            if name not in self.env:
                raise SyntaxError(f'unknown name {name}')
            return self.env[name]
        raise SyntaxError(f'bad factor {t}')

# ---------------------------------------------------------------- ranges
def node_range(node, ranges):
    k = node[0]
    if k == 'const':
        return (node[1], node[1])
    if k == 'var':
        return ranges[node[1]]
    if k == 'select':
        a = node_range(node[2], ranges); b = node_range(node[3], ranges)
        return (min(a[0], b[0]), max(a[1], b[1]))
    if k == 'call':
        fn, args = node[1], node[2]
        rs = [node_range(a, ranges) for a in args]
        if fn == 'abs':
            lo, hi = rs[0]
            return (0, max(abs(lo), abs(hi))) if lo < 0 < hi else (min(abs(lo), abs(hi)), max(abs(lo), abs(hi)))
        if fn == 'min': return (min(r[0] for r in rs), min(r[1] for r in rs))
        if fn == 'max': return (max(r[0] for r in rs), max(r[1] for r in rs))
        if fn == 'clamp':
            return (max(rs[0][0], rs[1][0]), min(rs[0][1], rs[2][1]))
        raise ValueError(f'unknown fn {fn}')
    if k == 'bin':
        op, l, r = node[1], node_range(node[2], ranges), node_range(node[3], ranges)
        if op == '+': return (l[0] + r[0], l[1] + r[1])
        if op == '-': return (l[0] - r[1], l[1] - r[0])
        if op == '*':
            ps = [l[0]*r[0], l[0]*r[1], l[1]*r[0], l[1]*r[1]]
            return (min(ps), max(ps))
        if op in ('//', '/'):
            if node[3][0] != 'const' or node[3][1] <= 0:
                raise ValueError('divisor must be positive constant (exact circuit)')
            d = node[3][1]
            return (math.floor(l[0]/d), math.floor(l[1]/d)) if op == '//' else (l[0]/d, l[1]/d)
        if op == '%':
            if node[3][0] != 'const' or node[3][1] <= 0:
                raise ValueError('mod divisor must be positive constant')
            return (0, node[3][1] - 1)
        if op in ('>=', '<=', '>', '<', '==', '!='):
            return (0, 1)
    raise ValueError(f'bad node {node}')

# ---------------------------------------------------------------- compiler
# Linear expr = dict {state_name: coef, '_bias': const}
def e_add(a, b, s=1.0):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0.0) + s * v
        if out[k] == 0: del out[k]
    return out

def e_scale(a, s):
    return {k: v * s for k, v in a.items() if v * s != 0}

class Compiler:
    """AST -> layered weight network. Materialised ops become units;
    linear ops fold into weight rows (compiler optimisation)."""
    def __init__(self, inputs):
        self.ranges = {n: (lo, hi) for n, lo, hi in inputs}
        self.state = [n for n, _, _ in inputs]
        self.units = []        # dicts with depth
        self.counter = 0
        self.memo = {}

    def fresh(self, tag):
        self.counter += 1
        return f'{tag}{self.counter}'

    def add_unit(self, kind, depth, **kw):
        name = self.fresh(kind[0])
        unit = {'name': name, 'kind': kind, 'depth': depth}
        unit.update(kw)
        self.units.append(unit)
        return name

    def step_expr(self, expr, lo, hi, thresholds, depth):
        """sum of step_t(expr) for t in thresholds -> expr over new units."""
        out = {}
        for t in thresholds:
            p = self.add_unit('relu', depth, weights=dict(expr), bias=-t + 1)
            m = self.add_unit('relu', depth, weights=dict(expr), bias=-t)
            out[p] = 1.0; out[m] = -1.0
        return out

    def compile(self, node):
        """Return (linear_expr, depth)."""
        key = repr(node)
        if key in self.memo:
            return self.memo[key]
        result = self._compile(node)
        if len(result[0]) > 4000:
            raise ValueError('expr explosion: spec too big for v1')
        self.memo[key] = result
        return result

    def _compile(self, node):
        k = node[0]
        if k == 'const':
            return ({'_bias': node[1]} if node[1] else {}), 0
        if k == 'var':
            return {node[1]: 1.0}, 0
        if k == 'select':
            ce, cd = self.compile(node[1])
            ae, ad = self.compile(node[2])
            be, bd = self.compile(node[3])
            diff = e_add(ae, be, -1)
            depth = max(cd, ad, bd) + 1
            g = self.add_unit('gated', depth, left=ce, right=diff)
            return e_add(be, {g: 1.0}), depth
        if k == 'call':
            fn, args = node[1], node[2]
            if fn == 'abs':
                e, d = self.compile(args[0])
                p = self.add_unit('relu', d + 1, weights=dict(e))
                m = self.add_unit('relu', d + 1, weights=e_scale(e, -1))
                return {p: 1.0, m: 1.0}, d + 1
            if fn in ('min', 'max'):
                ae, ad = self.compile(args[0]); be, bd = self.compile(args[1])
                # max(a,b) = (a+b+|a-b|)/2 ; min = (a+b-|a-b|)/2
                diff = e_add(ae, be, -1)
                depth = max(ad, bd) + 1
                p = self.add_unit('relu', depth, weights=dict(diff))
                m = self.add_unit('relu', depth, weights=e_scale(diff, -1))
                s = 0.5 if fn == 'max' else -0.5
                base = e_scale(e_add(ae, be), 0.5)
                return e_add(base, {p: s, m: s}), depth
            if fn == 'clamp':
                inner = CALL('min', CALL('max', args[0], args[1]), args[2])
                return self.compile(inner)
            raise ValueError(f'unknown fn {fn}')
        if k == 'bin':
            op = node[1]
            if op in ('+', '-'):
                ae, ad = self.compile(node[2]); be, bd = self.compile(node[3])
                return e_add(ae, be, 1 if op == '+' else -1), max(ad, bd)
            if op == '*':
                ae, ad = self.compile(node[2]); be, bd = self.compile(node[3])
                if set(ae) <= {'_bias'}:
                    return e_scale(be, ae.get('_bias', 0)), bd
                if set(be) <= {'_bias'}:
                    return e_scale(ae, be.get('_bias', 0)), ad
                depth = max(ad, bd) + 1
                g = self.add_unit('gated', depth, left=ae, right=be)
                return {g: 1.0}, depth
            if op == '/':   # exact rational scale, linear
                ae, ad = self.compile(node[2])
                return e_scale(ae, 1.0 / node[3][1]), ad
            if op == '//':
                if node[3][0] != 'const' or node[3][1] <= 0:
                    raise ValueError('divisor must be positive constant (exact circuit)')
                ae, ad = self.compile(node[2])
                d = int(node[3][1])
                lo, hi = node_range(node[2], self.ranges)
                if lo < 0:
                    raise ValueError('floor-div negative range not in v1')
                # Binary long division: O(log range) units, step-threshold
                # expansion er O(range/d) na. Compiler optimisation.
                rem, rd, q = dict(ae), ad, {}
                bit = 1
                while d * bit * 2 <= hi:
                    bit *= 2
                while bit >= 1:
                    chunk = d * bit
                    if chunk <= hi:
                        cond = self.step_expr(rem, 0, hi, [chunk], rd + 1)
                        rem = e_add(rem, e_scale(cond, -chunk))
                        q = e_add(q, e_scale(cond, bit))
                        rd += 1
                    bit //= 2
                return q, rd
            if op == '%':
                q = BIN('//', node[2], node[3])
                qe, qd = self.compile(q)
                ae, ad = self.compile(node[2])
                return e_add(ae, e_scale(qe, -node[3][1])), max(ad, qd)
            if op in ('>=', '>', '<=', '<', '==', '!='):
                # normalise to diff >= t  (integer domain)
                ae, ad = self.compile(node[2]); be, bd = self.compile(node[3])
                diff = e_add(ae, be, -1)
                depth = max(ad, bd) + 1
                lo, hi = node_range(BIN('-', node[2], node[3]), self.ranges)
                if op == '>=':   return self.step_expr(diff, lo, hi, [0], depth), depth
                if op == '>':    return self.step_expr(diff, lo, hi, [1], depth), depth
                if op == '<=':   return self.step_expr(e_scale(diff, -1), -hi, -lo, [0], depth), depth
                if op == '<':    return self.step_expr(e_scale(diff, -1), -hi, -lo, [1], depth), depth
                eq = e_add(self.step_expr(diff, lo, hi, [0], depth),
                           self.step_expr(diff, lo, hi, [1], depth), -1)
                if op == '==': return eq, depth
                return e_add({'_bias': 1.0}, eq, -1), depth
        raise ValueError(f'bad node {node}')

    def build(self, outputs):
        out_exprs = []
        for name, ast in outputs:
            expr, _ = self.compile(ast)
            out_exprs.append((name, expr))
        # schedule: layers by (depth, kind); state grows layer by layer
        layers = []
        state = list(self.state)
        for depth in sorted({u['depth'] for u in self.units}):
            for kind in ('gated', 'relu'):
                units = [u for u in self.units if u['depth'] == depth and u['kind'] == kind]
                if not units:
                    continue
                layers.append({'type': kind, 'depth': depth, 'units': units,
                               'input_names': list(state)})
                state += [u['name'] for u in units]
        return layers, state, out_exprs

def expr_row(expr, names):
    row = [float(expr.get(n, 0.0)) for n in names]
    return row, float(expr.get('_bias', 0.0))

def compile_spec(text, name='compiled'):
    p = Parser(text).parse()
    comp = Compiler(p.inputs)
    layers, state, out_exprs = comp.build(p.outputs)
    # materialise weight matrices
    net_layers = []
    nonzero = dense = 0
    for layer in layers:
        names = layer['input_names']; units = []
        for u in layer['units']:
            if layer['type'] == 'gated':
                lb = u['left'].get('_bias', 0.0); rb = u['right'].get('_bias', 0.0)
                lw = {k: v for k, v in u['left'].items() if k != '_bias'}
                rw = {k: v for k, v in u['right'].items() if k != '_bias'}
                units.append({'name': u['name'], 'left': lw, 'left_bias': lb,
                              'right': rw, 'right_bias': rb})
                nonzero += len(lw) + len(rw) + bool(lb) + bool(rb)
                dense += 2 * len(names) + 2
            else:
                b = u['weights'].get('_bias', 0.0) + u.get('bias', 0.0)
                w = {k: v for k, v in u['weights'].items() if k != '_bias'}
                units.append({'name': u['name'], 'weights': w, 'bias': b})
                nonzero += len(w) + bool(b)
                dense += len(names) + 1
        net_layers.append({'type': layer['type'], 'input_names': names, 'units': units})
    out_w, out_b = [], []
    for _, expr in out_exprs:
        b = expr.get('_bias', 0.0)
        row = {k: v for k, v in expr.items() if k != '_bias'}
        out_w.append(row); out_b.append(b)
        nonzero += len(row) + bool(b)
        dense += len(state) + 1
    net = {
        'name': name, 'compiler': 'weight-compiler-v1',
        'inputs': [n for n, _, _ in p.inputs],
        'input_ranges': {n: [lo, hi] for n, lo, hi in p.inputs},
        'outputs': [n for n, _ in out_exprs],
        'layers': net_layers, 'state_names': state,
        'output_weights': out_w, 'output_bias': out_b,
        'units': sum(len(l['units']) for l in net_layers),
        'nonzero_weights': nonzero, 'dense_slots': dense,
    }
    return net, p

def forward(net, rows):
    """rows: list of input lists -> list of output lists (sparse weights)."""
    results = []
    for row in rows:
        state = dict(zip(net['inputs'], row))
        for layer in net['layers']:
            for u in layer['units']:
                if layer['type'] == 'gated':
                    l = sum(w * state[n] for n, w in u['left'].items()) + u['left_bias']
                    r = sum(w * state[n] for n, w in u['right'].items()) + u['right_bias']
                    state[u['name']] = l * r
                else:
                    s = sum(w * state[n] for n, w in u['weights'].items()) + u['bias']
                    state[u['name']] = s if s > 0 else 0.0
        results.append([sum(w * state[n] for n, w in r.items()) + b
                        for r, b in zip(net['output_weights'], net['output_bias'])])
    return results

# ---------------------------------------------------------------- evaluator
def eval_node(node, env):
    k = node[0]
    if k == 'const': return node[1]
    if k == 'var': return env[node[1]]
    if k == 'select':
        return eval_node(node[2], env) if eval_node(node[1], env) else eval_node(node[3], env)
    if k == 'call':
        fn, a = node[1], [eval_node(x, env) for x in node[2]]
        return {'abs': abs, 'min': min, 'max': max}[fn](*a) if fn != 'clamp' else min(max(a[0], a[1]), a[2])
    op = node[1]; l = eval_node(node[2], env); r = eval_node(node[3], env)
    if op == '+': return l + r
    if op == '-': return l - r
    if op == '*': return l * r
    if op == '//': return l // r
    if op == '%': return l % r
    if op == '/': return l / r
    if op == '>=': return float(l >= r)
    if op == '<=': return float(l <= r)
    if op == '>': return float(l > r)
    if op == '<': return float(l < r)
    if op == '==': return float(l == r)
    if op == '!=': return float(l != r)
    raise ValueError(op)

def verify(net, parser, cases):
    """cases: list of input-value lists. Exact compare vs spec evaluator."""
    got = forward(net, cases)
    bad = []
    for row, g in zip(cases, got):
        env = dict(zip(net['inputs'], row))
        want = [eval_node(ast, env) for _, ast in parser.outputs]
        if any(abs(a - b) > 1e-9 for a, b in zip(g, want)):
            bad.append((row, want, g))
    return len(cases) - len(bad), len(cases), bad[:3]

def random_cases(net, n, seed):
    rng = random.Random(seed)
    return [[rng.randint(int(lo), int(hi)) for lo, hi in
             (net['input_ranges'][name] for name in net['inputs'])]
            for _ in range(n)]
