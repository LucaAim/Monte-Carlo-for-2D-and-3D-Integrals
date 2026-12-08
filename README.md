# Monte Carlo vs exact integration

A small web app: type a function with a calculator keypad, choose the interval,
and compare the **exact integral** with a **Monte Carlo estimate**.

- **2D:** area under f(x) on [a, b]
- **3D:** volume under f(x, y) on [a, b] × [c, d], with a rotating 3D plot

For every run the app shows the steps of the exact calculation, the Monte Carlo estimate with
its standard error and 95% interval, and a short NumPy/matplotlib script that reproduces the plot.

The maths is written in Python (`backend.py`) and runs **inside the browser** with
[Pyodide](https://pyodide.org), so there is no server: the page can be hosted on GitHub Pages
and opened with a link.

## Open it

**Online:** open the GitHub Pages link of this repository, `https://<user>.github.io/<repo>/`.

**On your computer:** browsers do not let a page opened as a file load `backend.py`,
so serve the folder with Python's built-in web server:

```
python -m http.server 8000
```

and open http://localhost:8000.

The first visit downloads Python and NumPy/SciPy/SymPy (about 30 MB, from the jsDelivr CDN)
and takes around 20 seconds; after that the browser caches them. An internet connection is needed.

### Publish on GitHub Pages

1. Create a repository on GitHub and push these files to its `main` branch.
2. In the repository: **Settings → Pages → Build and deployment → Deploy from a branch**,
   branch `main`, folder `/ (root)`, then **Save**.
3. After a minute the app is live at `https://<user>.github.io/<repo>/`.

### Run the generated Python scripts

The scripts shown under "Python code" run on any Python 3 with NumPy and matplotlib:

```
pip install -r requirements.txt
```

## How it works

| File | What it does |
|---|---|
| `backend.py` | the maths: SymPy (exact integral + steps), SciPy (numerical check), NumPy (Monte Carlo); runs in the browser via Pyodide |
| `worker.js` | loads Pyodide and `backend.py` in a Web Worker (a background thread), so the page never freezes |
| `index.html` | the page: loading screen, keypad, 2D plot (canvas), 3D plot (Plotly), results and steps (KaTeX); sends the inputs to `worker.js` |
| `lib/` | the JavaScript libraries and fonts (see `lib/THIRD_PARTY_LICENSES.md`) |

**Exact value.** SymPy finds the antiderivative F and uses F(b) − F(a) (in 3D: first x, then y).
The result is always checked against SciPy's numerical integration.
If SymPy needs more than 8 seconds, the page stops Python, restarts it and uses SciPy's value instead.

**Input checks.** While you type, the app checks that the whole region is inside the domain of f
(e.g. no ln(x) for x ≤ 0) and that f stays finite there (e.g. no 1/x across 0); otherwise Run is off
and a message says where the problem is. Limits must lie in [−1000, 1000] and n in 10 … 100,000.

**Monte Carlo (hit or miss).** Random points are thrown into a box that contains the graph.
Each point scores +1 (under the curve, above 0), −1 (above the curve, below 0) or 0.
The estimate is box size × average score; its standard error shrinks like 1/√n.

## Security

There is no server: everything runs in the visitor's own browser, in Pyodide's sandbox.
Formulas are still checked before SymPy reads them: only numbers, `+ - * / ^ ( )` and the
function names on the keypad are accepted.
