clear; clc; close all;

% Parameter
VG   = 0.5;          % V       (paper)
Cg   = 1.72e-6;      % F       (paper, C_gate)
CqB  = 0.39e-6;      % F       (hitungan, model B)
Cmin = 0.16e-6;      % F       (asumsi, model C)
kq   = 3.9e-6;       % F/V     (hitungan, model C)
Rlist = [3.3e3 1e5 5e5 5e6 11.6e6 50e6];   % ohm (asumsi)

% Nilai tunak
CeqB = 1/(1/Cg + 1/CqB);
VfinB = VG*CeqB/CqB;
vfinC = fzero(@(v) (Cmin*v + 0.5*kq*v^2)/Cg + v - VG, [0 VG]);

n = numel(Rlist);
t98A = zeros(1,n); t98B = zeros(1,n); t98C = zeros(1,n); t63C = zeros(1,n);

for k = 1:n
    R = Rlist(k);
    tend = 8*R*Cg;

    % Model A dan B: solusi analitik
    t98A(k) = -R*Cg*log(0.02);
    t98B(k) = -R*CeqB*log(0.02);

    % Model C: ODE nonlinier, x = [Q ; vq]
    f = @(t,x) [ (VG - x(1)/Cg - x(2))/R ; ...
        ((VG - x(1)/Cg - x(2))/R)/(Cmin + kq*abs(x(2))) ];
    opts = odeset('RelTol',1e-8,'AbsTol',1e-14);
    [t,x] = ode15s(f,[0 tend],[0;0],opts);

    vq = x(:,2);  vf = vq(end);
    [vu,iu] = unique(vq);
    t98C(k) = interp1(vu, t(iu), 0.98*vf);
    t63C(k) = interp1(vu, t(iu), 0.632*vf);

    if k == n   % simpan kurva R terbesar untuk plot
        tt = linspace(0, 700, 3000);
        vA = 1 - exp(-tt/(R*Cg));
        vB = 1 - exp(-tt/(R*CeqB));
        vC = interp1(t, vq/vf, tt, 'linear', 1);
    end
end

% Tabel hasil
fprintf('V_fin B = %.4f V | V_fin C = %.4f V | Cq(C, akhir) = %.3f uF\n', ...
    VfinB, vfinC, (Cmin + kq*vfinC)*1e6);
fprintf('%10s %12s %12s %12s %12s\n','R_el(ohm)','t98 A(s)','t98 B(s)','t98 C(s)','t63 C(s)');
for k = 1:n
    fprintf('%10.3g %12.4g %12.4g %12.4g %12.4g\n', ...
        Rlist(k), t98A(k), t98B(k), t98C(k), t63C(k));
end

% Grafik 1: kurva ternormalisasi untuk R_el = 50 Mohm
figure;
plot(tt, vA, tt, vB, tt, vC, 'LineWidth', 1.5); hold on;
yline(0.98, '--k');
grid on; xlabel('t (s)'); ylabel('Tegangan ternormalisasi (V/V_{akhir})');
legend('A: RC klasik','B: C_q konstan','C: C_q nonlinier','98%','Location','southeast');
title('Respons langkah, R_{el} = 50 M\Omega');

% Grafik 2: t98 terhadap R_el
figure;
loglog(Rlist, t98A, '-o', Rlist, t98B, '-s', Rlist, t98C, '-^', 'LineWidth', 1.5); hold on;
yline(100, '--k', 'Eksposur Raman 100 s');
grid on; xlabel('R_{el} (\Omega)'); ylabel('t_{98} (s)');
legend('A','B','C','Location','northwest');
title('Waktu stabilisasi (2%) terhadap R_{el}');