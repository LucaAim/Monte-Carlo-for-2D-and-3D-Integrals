"""
Monte Carlo vs exact integration - the maths.

This file runs inside the browser with Pyodide (Python compiled to WebAssembly), so the app
works as a plain web page: index.html loads Pyodide, then this file, then calls handle().

    SymPy  -> exact integral + the steps
    SciPy  -> numerical check of the exact value
    NumPy  -> Monte Carlo

2D: area under f(x) on [a, b].   3D: volume under f(x, y) on [a, b] x [c, d].
"""
import json
import re
import warnings

import numpy as np
import sympy as sp
from scipy import integrate
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations, rationalize,
                                        implicit_multiplication_application, convert_xor)
from sympy.printing.numpy import NumPyPrinter

x, y = sp.symbols('x y', real=True)
L = sp.latex                                             # SymPy expression -> LaTeX text


# ---------------------------------------------------------------- 1. reading the inputs

NAMES = {'x': x, 'y': y, 'e': sp.E, 'pi': sp.pi, 'ln': sp.log, 'log10': lambda t: sp.log(t, 10)}
RULES = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)   # "2x", "^", 0.5 -> 1/2
ALLOWED = {'x', 'y', 'e', 'pi', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh',
           'exp', 'ln', 'log', 'log10', 'sqrt', 'abs'}
MIN_N, MAX_N = 10, 100_000      # points: enough for a good estimate, few enough for the browser
MAX_LIMIT = 1000                # limits further out only give overflow (e.g. exp(5000))


def parse(text):
    """'2x^2 + sin(x)' -> SymPy expression.
    parse_expr runs Python's eval, so only numbers, + - * / ^ ( ) . and the names in ALLOWED get through."""
    text = str(text)
    if len(text) > 200 or not re.fullmatch(r'[0-9a-z+\-*/^(). ]*', text) or re.search(r'\.\s*[a-z]', text):
        raise ValueError(f'"{text[:40]}" is not a valid formula: use numbers, + - * / ^ ( ) and the keypad names')
    for word in re.findall(r'[a-z][a-z0-9]*', text):
        if word not in ALLOWED:
            raise ValueError(f'unknown name "{word}" (write products with *, e.g. x*sin(x))')
    return parse_expr(text, local_dict=NAMES, transformations=RULES)


def read_inputs(data):
    is3d = data['mode'] == '3d'
    f = parse(data['f'])
    unknown = f.free_symbols - ({x, y} if is3d else {x})
    if unknown:
        hint = ' (use the 3D button for y)' if unknown == {y} else ''
        raise ValueError('unknown symbol ' + ', '.join(sorted(map(str, unknown))) + hint)

    limits = [parse(data[k]) for k in ('abcd' if is3d else 'ab')]
    if not all(v.is_number and v.is_real for v in limits):
        raise ValueError('the limits must be real numbers')
    if any(abs(v) > MAX_LIMIT for v in limits):
        raise ValueError(f'keep the limits between -{MAX_LIMIT} and {MAX_LIMIT}')
    if limits[1] <= limits[0] or (is3d and limits[3] <= limits[2]):
        raise ValueError('each upper limit must be larger than the lower limit')

    n = str(data['n']).replace(',', '').replace(' ', '')
    if not n.isdigit() or not MIN_N <= int(n) <= MAX_N:
        raise ValueError(f'the number of points n must be a whole number from {MIN_N} to {MAX_N:,}')
    return is3d, f, limits, int(n)


def region(limits):
    """[a, b, c, d] as floats. In 2D there is no y, so c = d = 0."""
    v = [float(t) for t in limits]
    return v if len(v) == 4 else v + [0.0, 0.0]


def numpy_function(f):
    """SymPy expression -> NumPy function f(X, Y). Gives NaN where f is not a real number."""
    g = sp.lambdify([x, y], f, ['numpy', 'scipy'])

    def fn(X, Y=0.0):
        with np.errstate(all='ignore'):
            return np.asarray(g(X, Y), dtype=float) + 0 * X   # "+ 0*X": right shape even if f is a constant
    return fn


# ---------------------------------------------------------------- 2. checks + numerical integral

def domain_problem(fn, limits, is3d):
    """Checks f on a fine grid of the region. Returns a message if the region is not inside
    the domain of f (NaN, e.g. ln(-1)) or f blows up there (inf, e.g. 1/0), otherwise None."""
    a, b, c, d = region(limits)
    X, Y = np.meshgrid(np.linspace(a, b, 201 if is3d else 2001), np.linspace(c, d, 201 if is3d else 1))
    F = fn(X, Y)
    for bad, why in [(np.isnan(F), 'is outside the domain of f (f is not a real number there)'),
                     (np.isinf(F), 'is where f goes to infinity')]:
        if bad.any():
            where = f'x = {X[bad][0]:.4g}' + (f', y = {Y[bad][0]:.4g}' if is3d else '')
            return f'{where} {why}: choose limits where f is defined and finite.'
    return None


def check_finite(fn, limits, is3d):
    """The integral only exists in the normal sense if f is finite on the whole region."""
    problem = domain_problem(fn, limits, is3d)
    if problem:
        raise ValueError(problem)


def numerical(fn, limits, is3d):
    """SciPy's adaptive quadrature. Any warning (e.g. a singularity between the grid points) is an error."""
    a, b, c, d = region(limits)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        try:
            if is3d:
                return integrate.dblquad(lambda yy, xx: fn(xx, yy), a, b, c, d)
            return integrate.quad(fn, a, b, limit=200)
        except Exception:
            raise ValueError('SciPy cannot integrate f here: f probably has a singularity, '
                             'so the integral is improper or does not exist.')


# ---------------------------------------------------------------- 3. exact integral (SymPy) + steps

def step(title, *math, note=None):
    return {'title': title, 'math': list(math), 'note': note}


def brackets(f):
    return rf'\left({L(f)}\right)' if f.is_Add else L(f)


def exact_2d(f, a, b):
    """Area: integral of f(x) from a to b."""
    I = rf'\int_{{{L(a)}}}^{{{L(b)}}} {brackets(f)}\,dx'
    steps = [step('The integral to compute', I)]
    value = sp.simplify(sp.integrate(f, (x, a, b)))
    if value.has(sp.Integral):
        return None, steps + [step('No exact formula', note='SymPy cannot do this integral exactly.')]

    F = sp.integrate(f, x)                                       # antiderivative
    Fa, Fb = sp.simplify(F.subs(x, a)), sp.simplify(F.subs(x, b))
    if F.has(sp.Integral) or Fa.is_real is False or Fb.is_real is False or sp.simplify(Fb - Fa - value) != 0:
        # F jumps or is not real on [a, b] (e.g. log(x) for x < 0): F(b) - F(a) cannot be used
        return value, steps + [step('Exact value (computed directly by SymPy)', rf'{I} = {L(value)}')]

    steps.append(step('Find an antiderivative F(x)', rf'F(x) = \int {brackets(f)}\,dx = {L(F)}',
                      note="Check: F'(x) = f(x) ✓" if sp.simplify(sp.diff(F, x) - f) == 0 else None))
    steps.append(step('Fundamental theorem of calculus', rf'{I} = F({L(b)}) - F({L(a)})'))
    steps.append(step('Put in the limits', rf'F({L(b)}) = {L(Fb)}', rf'F({L(a)}) = {L(Fa)}',
                      rf'{I} = {L(Fb)} - \left({L(Fa)}\right) = {L(value)}'))
    return value, steps


def exact_3d(f, a, b, c, d):
    """Volume: integrate in x first, then in y (Fubini's theorem)."""
    I = rf'\int_{{{L(c)}}}^{{{L(d)}}}\int_{{{L(a)}}}^{{{L(b)}}} {brackets(f)}\,dx\,dy'
    steps = [step('The integral to compute', I, note='f is continuous on the rectangle, so by Fubini we can integrate in x first, then in y.')]
    G = sp.simplify(sp.integrate(f, (x, a, b)))                 # inner integral: a function of y
    value = sp.simplify(sp.integrate(G, (y, c, d)))
    if value.has(sp.Integral):
        return None, steps + [step('No exact formula', note='SymPy cannot do this integral exactly.')]
    steps.append(step('Inner integral (in x, y is a constant)', rf'G(y) = \int_{{{L(a)}}}^{{{L(b)}}} {brackets(f)}\,dx = {L(G)}'))
    steps.append(step('Outer integral (in y)', rf'{I} = \int_{{{L(c)}}}^{{{L(d)}}} {brackets(G)}\,dy = {L(value)}'))
    return value, steps


# ---------------------------------------------------------------- 4. Monte Carlo (hit or miss)

def monte_carlo(fn, limits, n, is3d):
    a, b, c, d = region(limits)
    X = np.random.uniform(a, b, n)              # 1. random points in the region
    Y = np.random.uniform(c, d, n)              #    (all 0 in 2D)
    F = fn(X, Y)
    if not np.isfinite(F).all():
        raise ValueError('f is not finite at a random point: the integral is improper.')

    lo, hi = min(0, F.min()), max(0, F.max())   # 2. box: contains 0 and f at every sample (-> unbiased)
    if lo == hi:
        hi = 1
    H = np.random.uniform(lo, hi, n)            # 3. random height in the box
    score = ((0 < H) & (H <= F)).astype(int) - ((F <= H) & (H < 0)).astype(int)   # +1, -1 or 0

    size = (b - a) * (d - c if is3d else 1) * (hi - lo)          # area (2D) or volume (3D) of the box
    estimate = size * score.mean()                               # 4. estimate and standard error
    se = size * score.std(ddof=1) / np.sqrt(n)

    k = min(n, 4000 if is3d else 50000)                          # points sent to the plot
    return {'n': n, 'estimate': estimate, 'se': se, 'low': estimate - 1.96 * se, 'high': estimate + 1.96 * se,
            'size': size, 'lo': lo, 'hi': hi, 'plus': int((score == 1).sum()), 'minus': int((score == -1).sum()),
            'x': X[:k].tolist(), 'y': Y[:k].tolist(), 'h': H[:k].tolist(), 'score': score[:k].tolist()}


def monte_carlo_steps(mc, limits, is3d):
    h, A, fx = ('z', 'V', 'f(x, y)') if is3d else ('y', 'A', 'f(x)')
    rect = ''.join(rf'[{L(limits[i])}, {L(limits[i + 1])}] \times ' for i in range(0, len(limits), 2))
    return [
        step('The box', rf'{rect}[{mc["lo"]:.6g}, {mc["hi"]:.6g}], \quad {A} = {mc["size"]:.6g}',
             note=f'It contains {h} = 0 and the graph at every random point (dashed in the plot).'),
        step('Score each random point',
             rf'S = \begin{{cases}} +1 & 0 < {h} \le {fx} \\ -1 & {fx} \le {h} < 0 \\ 0 & \text{{otherwise}} \end{{cases}}',
             note=f'For each point the average of {A}·S is the integral, so the estimate is unbiased.'),
        step('Estimate', rf'\hat I = {A}\cdot\frac{{N_+ - N_-}}{{n}} = {mc["size"]:.6g}\times\frac{{{mc["plus"]} - {mc["minus"]}}}{{{mc["n"]}}} = {mc["estimate"]:.6g}'),
        step('How precise is it?', rf'SE = \frac{{{A}\, s_S}}{{\sqrt n}} = {mc["se"]:.4g}',
             rf'95\%\ \text{{interval: }} \hat I \pm 1.96\,SE = [{mc["low"]:.6g},\ {mc["high"]:.6g}]',
             note='The error shrinks like 1/√n: 100× more points gives about 10× more precision.'),
    ]


# ---------------------------------------------------------------- 5. plot data + Python code

def plot_data(fn, limits, is3d):
    a, b, c, d = region(limits)
    if is3d:
        X, Y = np.meshgrid(np.linspace(a, b, 40), np.linspace(c, d, 40))
        Z = fn(X, Y)
        return {'x': X[0].tolist(), 'y': Y[:, 0].tolist(), 'z': np.where(np.isfinite(Z), Z, None).tolist()}
    X = np.linspace(a, b, 600)
    F = fn(X)
    return {'x': X.tolist(), 'y': np.where(np.isfinite(F), F, None).tolist()}


def python_code(f, limits, n, is3d):
    py = lambda e: NumPyPrinter().doprint(e).replace('numpy.', 'np.')
    body = py(f) + ('' if f.free_symbols else ' + 0 * x   # keeps an array shape for a constant f')
    lims = ', '.join(py(v) for v in limits)
    if not is3d:
        return f"""import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return {body}

a, b, n = {lims}, {n}

# 1. random x in [a, b]
x = np.random.uniform(a, b, n)
fx = f(x)

# 2. a box that contains the x-axis and the graph at every sampled x
ymin, ymax = min(0, fx.min()), max(0, fx.max())
if ymin == ymax:
    ymax = 1

# 3. random y in the box, and a score for each point
y = np.random.uniform(ymin, ymax, n)
above = (y > 0) & (y <= fx)     # under the curve, above the axis: +1
below = (y < 0) & (y >= fx)     # over the curve, below the axis:  -1
score = above.astype(int) - below.astype(int)

# 4. estimate, standard error and 95% interval
box_area = (b - a) * (ymax - ymin)
estimate = box_area * score.mean()
std_error = box_area * score.std(ddof=1) / np.sqrt(n)
print(f'estimate = {{estimate:.6f}} +/- {{1.96 * std_error:.6f}} (95%)')

xs = np.linspace(a, b, 400)
fig, ax = plt.subplots()
ax.scatter(x[above], y[above], s=4, label='+1 (above axis)')
ax.scatter(x[below], y[below], s=4, label='-1 (below axis)')
ax.scatter(x[score == 0], y[score == 0], s=4, c='lightgray', label='0 (outside)')
ax.plot(xs, f(xs) + 0 * xs, 'k')
ax.set_title(f'n = {{n}}   estimate = {{estimate:.3f}}')
ax.legend()
plt.show()"""
    return f"""import numpy as np
import matplotlib.pyplot as plt

def f(x, y):
    return {body}

a, b, c, d, n = {lims}, {n}

# 1. random (x, y) in the rectangle [a, b] x [c, d]
x = np.random.uniform(a, b, n)
y = np.random.uniform(c, d, n)
fxy = f(x, y)

# 2. a box that contains the plane z = 0 and the surface at every sampled (x, y)
zmin, zmax = min(0, fxy.min()), max(0, fxy.max())
if zmin == zmax:
    zmax = 1

# 3. random z in the box, and a score for each point
z = np.random.uniform(zmin, zmax, n)
above = (z > 0) & (z <= fxy)    # under the surface, above z = 0: +1
below = (z < 0) & (z >= fxy)    # over the surface, below z = 0:  -1
score = above.astype(int) - below.astype(int)

# 4. estimate, standard error and 95% interval
box_volume = (b - a) * (d - c) * (zmax - zmin)
estimate = box_volume * score.mean()
std_error = box_volume * score.std(ddof=1) / np.sqrt(n)
print(f'estimate = {{estimate:.6f}} +/- {{1.96 * std_error:.6f}} (95%)')

# rotating 3D plot
X, Y = np.meshgrid(np.linspace(a, b, 30), np.linspace(c, d, 30))
ax = plt.figure().add_subplot(projection='3d')
ax.plot_wireframe(X, Y, f(X, Y) + 0 * X, color='k', linewidth=0.5)
ax.scatter(x[above], y[above], z[above], s=4, label='+1')
ax.scatter(x[below], y[below], z[below], s=4, label='-1')
ax.set_title(f'n = {{n}}   estimate = {{estimate:.3f}}')
ax.legend()
for angle in range(0, 360, 2):
    ax.view_init(elev=25, azim=angle)
    plt.pause(0.05)
plt.show()"""


# ---------------------------------------------------------------- 6. the two requests from the page

def preview(data):
    """While typing: the formula in LaTeX, the curve/surface to draw, and any problem with the limits."""
    is3d, f, limits, n = read_inputs(data)
    fn = numpy_function(f)
    return {'latex': L(f), 'plot': plot_data(fn, limits, is3d), 'code': python_code(f, limits, n, is3d),
            'problem': domain_problem(fn, limits, is3d)}


def run(data):
    """The Run button: exact integral, numerical check, Monte Carlo."""
    is3d, f, limits, n = read_inputs(data)
    fn = numpy_function(f)
    check_finite(fn, limits, is3d)
    num, num_error = numerical(fn, limits, is3d)

    if data.get('exact', True):
        exact, steps = exact_3d(f, *limits) if is3d else exact_2d(f, *limits)
    else:                                                        # the page stopped SymPy (time limit)
        exact, steps = None, [step('No exact formula', note='SymPy took too long on this integral, so it was stopped.')]
    if exact is not None and abs(float(exact) - num) > 1e-6 * (1 + abs(num)) + 10 * num_error:
        steps.append(step('⚠ The exact value does not agree with SciPy', note='so the numerical value is used.'))
        exact = None
    if exact is None:
        steps.append(step('Numerical value (SciPy)', rf'\approx {num:.10g}', note=f'estimated error {num_error:.1e}'))
    else:
        steps.append(step('Check with SciPy (numerical)', rf'\approx {num:.10g}', note='✓ agrees with the exact value'))
    value = num if exact is None else float(exact)

    mc = monte_carlo(fn, limits, n, is3d)
    return {'latex': L(f), 'plot': plot_data(fn, limits, is3d), 'code': python_code(f, limits, n, is3d),
            'value': value, 'exact': None if exact is None else L(exact), 'num_error': num_error,
            'mc': mc, 'steps': steps, 'mcSteps': monte_carlo_steps(mc, limits, is3d)}


# ---------------------------------------------------------------- 7. called from the page (index.html)

def handle(action, text):
    """action = 'preview' or 'run', text = the inputs as JSON. Returns the answer as JSON."""
    try:
        answer = {'preview': preview, 'run': run}[action](json.loads(text))
    except Exception as err:
        answer = {'error': str(err)}
    return json.dumps(answer)
