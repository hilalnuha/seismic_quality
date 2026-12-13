# seismic_quality

Python code for the experiments in the paper **"Novel Weighted Metric for Full-Reference Seismic Data Quality Assessment"**, which proposes the enhanced normalized mean squared error (eNMSE) for seismic data quality assessment.

## Contents

- `seislab.py` – seismic data processing flow (trace editing, gain, band-pass filter, spiking deconvolution, AGC, CMP sorting, velocity analysis, NMO, stacking), re-implemented in Python following Mousa and Al-Shuhail (2011)
- `metrics.py` – MSE, NMSE, SNR, eNMSE and Pearson correlation
- `distortions.py` – DCT lossy compression and additive white Gaussian noise (AWGN) at a target SNR
- `synthetic.py` – synthetic seismic line with the same acquisition geometry as the real data
- `run_experiment.py` – full experiment (tables, figures and correlations)
- `export_publication_figures.py` – figures used in the paper

## Usage

```bash
pip install numpy scipy pandas matplotlib
python run_experiment.py --data Book_Seismic_Data.mat --out results
```

The real data set (`Book_Seismic_Data.mat`, East Texas line) accompanies Mousa and Al-Shuhail (2011) and is not included in this repository.

## Citation

If you use this code, please cite:

> H. H. Nuha, B. Liu, M. Mohandes, H. R. P. Sailellah, S. I. Hisham, and A. G. Putrada, "Novel weighted metric for full-reference seismic data quality assessment," *Journal Européen des Systèmes Automatisés (JESA)*, 2026, in press.

```bibtex
@article{nuha2026enmse,
  author  = {Nuha, Hilal Hudan and Liu, Bo and Mohandes, Mohamed and Sailellah, Hassan Rizky Putra and Hisham, Syifak Izhar and Putrada, Aji Gautama},
  title   = {Novel Weighted Metric for Full-Reference Seismic Data Quality Assessment},
  journal = {Journal Europ{\'e}en des Syst{\`e}mes Automatis{\'e}s},
  year    = {2026},
  note    = {In press}
}
```

The weighted metric was first introduced in:

> H. Nuha, B. Liu, M. Mohandes, and A. Al-Shaikhi, "A weighted metric for semi-blind seismic data quality assessment," in *Advances in Geophysics, Tectonics and Petroleum Geosciences (CAJG 2019)*, Advances in Science, Technology & Innovation, Springer, Cham, 2022, pp. 265–268. https://doi.org/10.1007/978-3-030-73026-0_61

```bibtex
@inproceedings{nuha2022weighted,
  author    = {Nuha, Hilal and Liu, Bo and Mohandes, Mohamed and Al-Shaikhi, Ali},
  title     = {A Weighted Metric for Semi-Blind Seismic Data Quality Assessment},
  booktitle = {Advances in Geophysics, Tectonics and Petroleum Geosciences (CAJG 2019)},
  series    = {Advances in Science, Technology \& Innovation},
  publisher = {Springer, Cham},
  year      = {2022},
  pages     = {265--268},
  doi       = {10.1007/978-3-030-73026-0_61}
}
```
