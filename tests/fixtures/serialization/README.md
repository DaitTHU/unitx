# Fixed version 2 records

`v2-0.19.1.json` was written by the unmodified **unitx v0.19.1** source at
commit `4e10be91301ef61a797eb31e612f690aee5200a3`. Its SHA-256 is
`9940de043edd4f4a0fd69585ba5501a6a770160c5a6af13dc83a2eddf0bbed89`.
The writer's `src/unitx/serialization.py` SHA-256 is
`3ff798597e407b9690fe75d4212d0f3e0b79e2075f434b41cbfd1ff2ca1a70d0`.
Generation used Python 3.12 and verified that `unitx.__file__` came from the
exported release source, independently of the working-tree reader.

The seven records cover an exact extra unit scale, named and anonymous affine
and logarithmic coordinates, and application-owned unit/coordinate definitions.
The anonymous mappings retain their full reference and difference units; the
logarithmic mapping also has a nonzero `at` reading. Custom definitions use
the stable module-level catalogue in `catalogue.py`. No process-local UUID
occurs in the records.

Compatibility tests read this file directly and check its physical values,
formal units, numerical types and definition identities. They do not invoke
the writer. A fresh process proves that custom definitions must be loaded
explicitly and can resolve by their catalogue locations; matching spellings
with a different definition identity are rejected without changing the registry.

To reproduce the existing sample deliberately, export the release separately
and make its source precede the checkout on Python's module search path:

```sh
git archive --format=tar --output=/tmp/unitx-v0.19.1.tar v0.19.1
mkdir -p /tmp/unitx-v0.19.1
tar -xf /tmp/unitx-v0.19.1.tar -C /tmp/unitx-v0.19.1
PYTHONPATH="/tmp/unitx-v0.19.1/src:$PWD" python -m tests.fixtures.serialization.generate_v2
```

The small generation script refuses a different writer hash. Do not update
this fixture merely because the current writer changes: add a separately
named sample when another writer version needs a permanent compatibility test.
Keep this catalogue's module path and definitions stable.
