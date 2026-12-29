"""Keep scientific examples runnable and notebooks free of generated Git payloads."""

from __future__ import annotations

import json
import re
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ._notebooks import notebook_source

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / 'examples').glob('*.ipynb'))


@pytest.mark.parametrize('name', ['blackbody_spectrum', 'measurement_fit', 'sampled_signal'])
def test_scientific_workflow(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip('numpy')
    matplotlib = pytest.importorskip('matplotlib')
    if name == 'measurement_fit':
        pytest.importorskip('scipy')
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    from unitx.si import si

    examples = Path(__file__).resolve().parents[1] / 'examples'
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.setattr(plt, 'show', lambda: None)
    try:
        result = runpy.run_path(str(examples / f'{name}.py'), run_name='__main__')
        lines = result['ax'].get_lines()
        if name == 'blackbody_spectrum':
            assert len(lines) == 3
            for index, line in enumerate(lines):
                np.testing.assert_array_equal(line.get_ydata(), result['radiance'].value[:, index])
        elif name == 'measurement_fit':
            np.testing.assert_array_equal(lines[0].get_xdata(), result['time'].value_in(si.ms))
            np.testing.assert_array_equal(lines[0].get_ydata(), result['signal'].value_in(si.mV))
            np.testing.assert_array_equal(
                lines[-1].get_ydata(), result['prediction'].value_in(si.mV)
            )
            segments = result['ax'].collections[0].get_segments()
            widths = np.array([segment[1, 1] - segment[0, 1] for segment in segments])
            np.testing.assert_allclose(widths, 2 * result['sigma'].value_in(si.mV))
        else:
            np.testing.assert_array_equal(
                lines[0].get_ydata(), result['restored_power'].value_in(si.W)
            )
    finally:
        plt.close('all')


def _run_guide(guide: str) -> dict[str, Any]:
    pytest.importorskip('numpy')
    path = Path(__file__).resolve().parents[1] / f'docs/{guide}.md'
    blocks = re.findall(r'^```python\n(.*?)^```', path.read_text(encoding='utf-8'), re.M | re.S)
    assert blocks, f'Keep runnable Python examples in {path}.'
    namespace: dict[str, Any] = {'__name__': '__main__'}
    for index, source in enumerate(blocks, start=1):
        exec(compile(source, f'{path}:python block {index}', 'exec'), namespace)
    return namespace


def test_quickstart_plot(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip('numpy')
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    from unitx.si import si

    monkeypatch.setattr(plt, 'show', lambda: None)
    try:
        namespace = _run_guide('quickstart')
        assert namespace['position'][-1] == 12 * si.m
        line = namespace['ax'].get_lines()[0]
        np.testing.assert_array_equal(line.get_ydata(), namespace['position'].value_in(si.m))
    finally:
        plt.close('all')


@pytest.mark.parametrize(
    'guide', ['calculus', 'compatibility', 'creation', 'fft', 'histograms', 'methods', 'writes']
)
def test_numpy_documentation(guide: str) -> None:
    _run_guide(f'numpy/{guide}')


def test_readme_python_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip('numpy')
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    from unitx import Quantity, Unit

    path = Path(__file__).resolve().parents[1] / 'README.md'
    blocks = re.findall(r'^```python\n(.*?)^```', path.read_text(encoding='utf-8'), re.M | re.S)
    assert blocks, 'Keep runnable Python examples in the README.'
    namespace = {'__name__': '__main__'}
    monkeypatch.setattr(plt, 'show', lambda: None)
    try:
        # Later blocks may reuse imports and variables introduced earlier.
        for index, source in enumerate(blocks, start=1):
            exec(compile(source, f'{path}:python block {index}', 'exec'), namespace)

        radiance = namespace['radiance']
        assert isinstance(radiance, Quantity) and radiance.shape == (100, 3)
        assert radiance.unit == Unit('kW/sr/m2/nm')
        assert np.all(np.isfinite(radiance.value)) and np.all(radiance.value >= 0)
        lines = namespace['ax'].get_lines()
        assert len(lines) == 3
        for index, line in enumerate(lines):
            np.testing.assert_array_equal(line.get_xdata(), namespace['wavelength'].value[:, 0])
            np.testing.assert_array_equal(line.get_ydata(), radiance.value[:, index])
    finally:
        plt.close('all')


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_clean_source(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding='utf-8'))
    assert not notebook['metadata'].get('widgets'), 'Clear saved widget state before committing.'
    for cell in notebook['cells']:
        assert not cell.get('attachments'), 'Keep generated images out of notebooks in Git.'
        if cell['cell_type'] == 'markdown':
            source = ''.join(cell['source'])
            assert r'\[' not in source and r'\]' not in source, 'Use $$ for display equations.'
        if cell['cell_type'] == 'code':
            assert cell['outputs'] == [], 'Clear notebook outputs before committing.'
            assert cell['execution_count'] is None, (
                'Clear notebook execution counts before committing.'
            )


@pytest.mark.parametrize(
    'path', [path for path in NOTEBOOKS if path.stem != 'blackbody'], ids=lambda path: path.stem
)
def test_notebook_physics(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('numpy')
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    # Match Jupyter's access to companion modules beside the notebook.
    monkeypatch.syspath_prepend(str(path.parent))
    monkeypatch.setattr(plt, 'show', lambda: None)
    try:
        exec(compile(notebook_source(path), str(path), 'exec'), {'__name__': '__main__'})
    finally:
        plt.close('all')


def test_nonlinear_fit_example() -> None:
    pytest.importorskip('scipy')
    path = Path(__file__).resolve().parents[1] / 'examples/nonlinear_fit.py'
    exec(compile(path.read_text(), str(path), 'exec'), {'__name__': '__main__'})


@pytest.mark.parametrize('time_unit,signal_unit', [('s', 'V'), ('ms', 'mV')])
def test_decay_jacobian_normalized_derivatives(time_unit: str, signal_unit: str) -> None:
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from unitx import Quantity
    from unitx.si import si

    path = Path(__file__).resolve().parents[1] / 'examples/nonlinear_fit.py'
    jacobian = runpy.run_path(str(path))['decay_jacobian']
    times = np.linspace(0.0, 6.0, 41)
    time = Quantity(times, si.s).to(time_unit)
    sigma = (0.02 * si.V).to(signal_unit)
    # Check away from the initial guess and optimum, including zero amplitude.
    for parameters in (np.array([2.5, 1.7]), np.array([0.0, 0.4]), np.array([0.3, 4.0])):
        numerical = np.empty((times.size, 2))
        for column in range(2):
            offset = np.zeros(2)
            offset[column] = 1e-5
            high, low = parameters + offset, parameters - offset
            numerical[:, column] = (
                high[0] * np.exp(-times / high[1]) - low[0] * np.exp(-times / low[1])
            ) / (2e-5 * 0.02)
        actual = jacobian(parameters, time, sigma)
        np.testing.assert_allclose(actual, numerical, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('noisy', [False, True])
def test_decay_fit_jacobian_equivalence(noisy: bool) -> None:
    np = pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    from unitx import Quantity
    from unitx.si import si

    path = Path(__file__).resolve().parents[1] / 'examples/nonlinear_fit.py'
    fit = runpy.run_path(str(path))['fit_decay']
    time = Quantity(np.linspace(0.0, 6.0, 41), si.s)
    signal = 2.5 * si.V * np.exp(-time / (1.7 * si.s))
    if noisy:
        signal += Quantity(np.random.default_rng(20261029).normal(0.0, 0.02, time.shape), si.V)
    sigma = 0.02 * si.V
    finite = fit(time, signal, sigma, analytic_jacobian=False)
    analytic = fit(time.to(si.ms), signal.to(si.mV), sigma.to(si.mV))
    for actual, expected in zip(analytic[:2], finite[:2], strict=True):
        np.testing.assert_allclose(actual.value_in(expected.unit), expected.value, rtol=1e-7)
    np.testing.assert_allclose(analytic[2], finite[2], rtol=1e-6)


@pytest.mark.parametrize('guide', ['array-storage', 'numpy', 'scientific-boundaries', 'testing'])
def test_scientific_documentation(guide: str) -> None:
    _run_guide(guide)


type _SweepArchive = tuple[Callable[[dict[str, Any]], object], dict[str, Any]]


@pytest.fixture(scope='module')
def sweep_example() -> _SweepArchive:
    example = _run_guide('array-storage')
    import numpy as np

    archive = example['archive']
    archive.seek(0)
    with np.load(archive, allow_pickle=False) as saved:
        return example['read_sweep'], dict(saved)


@pytest.fixture
def sweep_archive(sweep_example: _SweepArchive) -> _SweepArchive:
    read_sweep, fields = sweep_example
    return read_sweep, fields.copy()


def test_array_storage_invalid_fields(sweep_archive: _SweepArchive) -> None:
    read_sweep, saved = sweep_archive
    del saved['level']
    with pytest.raises(ValueError, match='Unexpected archive fields'):
        read_sweep(saved)


def test_array_storage_invalid_metadata(sweep_archive: _SweepArchive) -> None:
    import numpy as np

    read_sweep, saved = sweep_archive
    records = json.loads(saved['metadata'].item())
    records['time'] = records.pop('frequency')
    saved['metadata'] = np.array(json.dumps(records))
    with pytest.raises(ValueError, match='Unit records must match'):
        read_sweep(saved)


@pytest.mark.parametrize('field', ['voltage', 'temperature'])
def test_array_storage_invalid_unit(sweep_archive: _SweepArchive, field: str) -> None:
    import numpy as np

    from unitx.serialization import to_dict
    from unitx.si import si

    read_sweep, saved = sweep_archive
    records = json.loads(saved['metadata'].item())
    records[field] = to_dict(si.Hz if field == 'voltage' else si.K)
    saved['metadata'] = np.array(json.dumps(records))
    with pytest.raises(ValueError, match=f'Unexpected unit family or dimension for {field}'):
        read_sweep(saved)


def test_array_storage_invalid_convention(sweep_archive: _SweepArchive) -> None:
    import numpy as np

    from unitx.serialization import to_dict
    from unitx.si import si

    read_sweep, saved = sweep_archive
    records = json.loads(saved['metadata'].item())
    records['level'] = to_dict(si.dB(si.mW, kind='amplitude'))
    saved['metadata'] = np.array(json.dumps(records))
    with pytest.raises(ValueError, match='Unexpected logarithmic convention for level'):
        read_sweep(saved)


@pytest.mark.parametrize('change', ['dtype', 'shape'])
def test_array_storage_invalid_values(sweep_archive: _SweepArchive, change: str) -> None:
    import numpy as np

    read_sweep, saved = sweep_archive
    voltage = saved['voltage']
    saved['voltage'] = voltage.astype(np.complex128) if change == 'dtype' else voltage.T
    with pytest.raises(ValueError, match='Unexpected dtype or shape for voltage'):
        read_sweep(saved)
