# Exporting the Spike2 recordings

`process.py` reads each subject's TMS input-output curve from
`sourcedata/sub-*/TMS/spike2.npz`. Those `.npz` files are produced once, out of
band, by `tools/smrx_export.py`.

They are not produced by the main pipeline because reading Spike2's SON64
(`.smrx`) format requires CED's closed-source `sonpy`, and:

* `sonpy`'s only macOS wheel is tagged `macosx_10_15_universal2` but contains an
  **x86_64-only** Mach-O (`lipo -archs` says so). pip matches the tag, installs
  it, and `import sonpy` then fails on Apple Silicon.
* The `.so` is additionally linked against python.org's framework build, so it
  will not load against a Homebrew or conda interpreter without repointing it.
* No pure-Python SON64 reader exists. `neo` handles the older `.smr` only, and
  everything else wraps `sonpy`.

So the export runs under a throwaway x86_64 interpreter — natively on `linux-64`,
under Rosetta 2 on `osx-arm64` — and the main environment stays clean.

## Bootstrap

```sh
# One x86_64 CPython 3.14. On macOS this needs Rosetta 2 (`softwareupdate --install-rosetta`).
uv venv --python cpython-3.14-macos-x86_64 .venv-smrx     # linux-64: drop the -macos-x86_64 suffix
uv pip install --python .venv-smrx/bin/python sonpy numpy
```

On macOS, repoint the extension at an x86_64 `libpython` and re-sign it:

```sh
SO=.venv-smrx/lib/python3.14/site-packages/sonpy/sonpy.cpython-314-darwin.so
install_name_tool -change \
  /Library/Frameworks/Python.framework/Versions/3.14/Python \
  /usr/local/opt/python@3.14/Frameworks/Python.framework/Versions/3.14/Python "$SO"
codesign --force --sign - "$SO"

.venv-smrx/bin/python -c "import sonpy; print('ok')"
```

(`/usr/local` is the x86_64 Homebrew prefix; `brew --prefix` on an arm64 shell
returns `/opt/homebrew`, whose `libpython` is the wrong architecture.)

## Run

```sh
.venv-smrx/bin/python tools/smrx_export.py --report
```

This writes `sourcedata/sub-*/TMS/spike2*.npz` and `qc/tms_reconciliation.tsv`.
`sourcedata/` is gitignored, so the `.npz` files are local artefacts.

## What the report is for

Each session archive holds three overlapping records, and they do not describe the
same thing:

| file | what it actually is |
| --- | --- |
| `spike2.smrx` | the 120-pulse input-output curve: 2 kHz EMG gated into one 1 s sweep per stimulus, plus the trigger times |
| `mep.xlsx` | either the lab's scored MEP amplitudes, or (for most subjects) only the 20x6 randomisation grid of intensities |
| `emg.csv` | a **separate** Delsys Trigno recording of ~30 stimuli at a fixed 10 s interval — not the input-output curve |

`qc/tms_reconciliation.tsv` lays these side by side so the mismatch stays visible:
`emg.csv` runs ~330 s with ~30 responses while `spike2.smrx` runs ~630 s with 120
triggers. Only the Spike2 recording is published.
