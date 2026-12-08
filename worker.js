// Python (Pyodide) runs here, in a Web Worker: a background thread of the page.
// So a long calculation never freezes the page, and the page can stop it (index.html, section 2).
import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';

const python = (async () => {
  const py = await loadPyodide();
  postMessage({ loading: 'Loading NumPy, SciPy and SymPy…' });
  await py.loadPackage(['numpy', 'scipy', 'sympy']);
  py.runPython(await (await fetch('backend.py')).text());
  return py.globals.get('handle');
})();

python.then(() => postMessage({ ready: true }),
            err => postMessage({ failed: String(err) }));

// The page sends {id, action, text}; we answer {id, answer} with backend.py's handle().
onmessage = async (event) => {
  const handle = await python;
  postMessage({ id: event.data.id, answer: handle(event.data.action, event.data.text) });
};
