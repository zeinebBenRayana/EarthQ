# data/

```
data/
├── final_outputs/   ← already included: trained models, feature matrix, metrics, figures
├── chunk2.csv       ← NOT included (raw STEAD metadata)
├── chunk2.hdf5      ← NOT included (raw STEAD waveforms, many GB)
├── chunk3.csv       ← NOT included
└── chunk3.hdf5      ← NOT included
```

## Do I need the raw STEAD files?

| I want to...                                   | Raw files needed? |
|------------------------------------------------|-------------------|
| Run the API + dashboard                        | **No** – everything it needs is in `final_outputs/` |
| Look at the models, figures and metrics        | **No** |
| Re-run the whole notebook from the first cell  | **Yes** – it reads the chunk CSVs (metadata) and HDF5 files (waveforms) |

## Getting the raw files

STEAD (STanford EArthquake Dataset) is public: https://github.com/smousavi05/STEAD

This project uses **chunk2** and **chunk3**. Download each `.hdf5` and its matching `.csv`
and place the four files directly in this `data/` folder, with exactly these names:
`chunk2.csv`, `chunk2.hdf5`, `chunk3.csv`, `chunk3.hdf5`.

The notebook finds this folder automatically (it uses the project's `data/` folder, so you do not need to edit any paths).
