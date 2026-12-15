
reset

set terminal pngcairo enhanced size 1200,800 font "Times New Roman,14"

set datafile separator whitespace
set datafile commentschars "#"
set datafile missing "-"

set xlabel "Diameter bola, d (mm)"
set ylabel "Kecepatan terminal, Vt (m/s)"

set grid
set border linewidth 1.2
set tics out
set key outside bottom center horizontal

# Grafik D = 40 mm
set output "Grafik_D40.png"
set title "Kecepatan Terminal (D = 40 mm)"
set xrange [0:22]
set yrange [0:*]

plot "D40.txt" using 1:2 with linespoints pt 7 lw 2 title "Eksperimen", \
     "" using 1:3 with linespoints pt 5 lw 2 title "Model 1 - Stokes", \
     "" using 1:4 with linespoints pt 9 lw 2 title "Model 2 - Stokes-Oseen", \
     "" using 1:5 with linespoints pt 11 lw 2 title "Model 3 - Koreksi Dinding"


# Grafik D = 30 mm
set output "Grafik_D30.png"
set title "Kecepatan Terminal (D = 30 mm)"

plot "D30.txt" using 1:2 with linespoints pt 7 lw 2 title "Eksperimen", \
     "" using 1:3 with linespoints pt 5 lw 2 title "Model 1 - Stokes", \
     "" using 1:4 with linespoints pt 9 lw 2 title "Model 2 - Stokes-Oseen", \
     "" using 1:5 with linespoints pt 11 lw 2 title "Model 3 - Koreksi Dinding"


# Grafik D = 16.5 mm
set output "Grafik_D16_5.png"
set title "Kecepatan Terminal (D = 16.5 mm)"

plot "D16_5.txt" using 1:2 with linespoints pt 7 lw 2 title "Eksperimen", \
     "" using 1:3 with linespoints pt 5 lw 2 title "Model 1 - Stokes", \
     "" using 1:4 with linespoints pt 9 lw 2 title "Model 2 - Stokes-Oseen", \
     "" using 1:5 with linespoints pt 11 lw 2 title "Model 3 - Koreksi Dinding"

unset output
