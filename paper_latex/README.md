# Pemodelan dan Validasi Viskometer Bola Jatuh (IEEE Conference LaTeX)

Paper IEEE Conference format dalam LaTeX, dikonversi dari dokumen Word asli.

## Struktur Folder

```
paper_latex/
├── paper.tex          # File LaTeX utama (IEEEtran conference)
├── figures/
│   ├── fig1.png       # Fig. 1 - Skema gaya
│   ├── fig2.png       # Fig. 2 - Vt vs d (D=40 mm)
│   ├── fig3.png       # Fig. 3 - Vt vs d (D=30 mm)
│   ├── fig4.png       # Fig. 4 - Vt vs d (D=16.5 mm)
│   ├── fig5.png       # Fig. 5 - Verifikasi MATLAB vs Python
│   ├── fig6.png       # Fig. 6 - Dashboard panel
│   └── fig7.png       # Fig. 7 - Dashboard grafik
└── README.md
```

## Cara Compile

```bash
pdflatex paper.tex
pdflatex paper.tex   # jalankan 2x untuk cross-reference
```

Atau dengan `latexmk`:
```bash
latexmk -pdf paper.tex
```

## Catatan

- Template: `IEEEtran` conference class
- Semua gambar diekstrak dari file Word asli
- Referensi sudah dalam format `\bibitem`
- Equation numbering dan table/figure labels sudah disiapkan
