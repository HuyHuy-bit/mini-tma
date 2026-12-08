%% plot_paper.m — Generate IEEE publication figures from analysis/data/*.csv
% Requires MATLAB R2019b+ (uses tiledlayout and exportgraphics).
% Outputs vector PDF and 300-dpi PNG files into paper/figures/matlab/.

clear; close all; clc;

script_dir = fileparts(mfilename('fullpath'));
data_dir = fullfile(script_dir, 'data');
out_dir = fullfile(fileparts(script_dir), 'paper', 'figures', 'matlab');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

grid_tbl = readtable(fullfile(data_dir, 'matmul16_grid.csv'));
setup_tbl = readtable(fullfile(data_dir, 'tma_setup_sweep.csv'));
bisect_tbl = readtable(fullfile(data_dir, 'tma_bisections.csv'));
synth_tbl = readtable(fullfile(data_dir, 'sky130_synthesis.csv'));

set(groot, 'defaultAxesFontName', 'Helvetica');
set(groot, 'defaultTextFontName', 'Helvetica');
set(groot, 'defaultAxesFontSize', 9);

% Okabe-Ito colorblind-safe palette
c_ap = [0.55 0.55 0.55];
c_b  = [0.90 0.62 0.00];
c_c  = [0.34 0.71 0.91];
c_d  = [0.00 0.45 0.70];
c_e  = [0.00 0.62 0.45];
c_ref = [0.84 0.37 0.00];
c_ss  = [0.80 0.47 0.65];

settings = {'default', 'L8', 'BW05', 'L8_BW025', 'L32_BW025'};
setting_labels = {'default', 'L8', 'BW0.5', 'L8 BW0.25', 'L32 BW0.25'};
kernels = {'Ap', 'B', 'C', 'D', 'E'};
kernel_labels = {'A'' (coarse)', 'B (SW tiled)', 'C (SW DB)', 'D (TMA)', 'E (TMA DB)'};
k_colors = {c_ap, c_b, c_c, c_d, c_e};

%% Figure 1: DRAM sweep at THREADS_PER_BLOCK=4 (1w vs 2w)
fig1 = figure('Units', 'inches', 'Position', [1 1 7.1 2.9], 'Color', 'w');
tl1 = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
warp_titles = {'(a) 1 Warp per Core', '(b) 2 Warps per Core'};
for w_idx = 1:2
    nexttile;
    mat = zeros(numel(settings), numel(kernels));
    for s_idx = 1:numel(settings)
        for k_idx = 1:numel(kernels)
            mask = grid_tbl.block_size == 4 & grid_tbl.warps == w_idx ...
                 & strcmp(grid_tbl.setting, settings{s_idx}) & strcmp(grid_tbl.kernel, kernels{k_idx});
            mat(s_idx, k_idx) = grid_tbl.cycles(mask) / 1000.0;
        end
    end
    hb = bar(mat, 'grouped');
    for k_idx = 1:numel(kernels)
        hb(k_idx).FaceColor = k_colors{k_idx};
        hb(k_idx).EdgeColor = 'none';
    end
    set(gca, 'XTickLabel', setting_labels, 'XTickLabelRotation', 18);
    ylabel('Execution Cycles (\times 10^3)');
    title(warp_titles{w_idx}, 'FontWeight', 'bold');
    ylim([0 65]);
    grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
    if w_idx == 1
        lg = legend(kernel_labels, 'Orientation', 'horizontal', 'Location', 'northoutside', 'Box', 'off');
        lg.Layout.Tile = 'north';
    end
end
export_fig(fig1, out_dir, 'fig1_dram_sweep_b4');

%% Figure 2: Execution cycle breakdown at L32 BW0.25 (1 warp, B_T = 2, 4, 8)
fig2 = figure('Units', 'inches', 'Position', [1 1 7.1 2.8], 'Color', 'w');
tl2 = tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
bs_list = [2, 4, 8];
for b_idx = 1:numel(bs_list)
    bs = bs_list(b_idx);
    nexttile;
    stacks = zeros(numel(kernels), 3); % [Active/Compute+Fetch, Global Stall, TMA Stall]
    for k_idx = 1:numel(kernels)
        mask = grid_tbl.block_size == bs & grid_tbl.warps == 1 ...
             & strcmp(grid_tbl.setting, 'L32_BW025') & strcmp(grid_tbl.kernel, kernels{k_idx});
        cyc = grid_tbl.cycles(mask);
        g_st = cyc * grid_tbl.global_stall(mask);
        t_st = cyc * grid_tbl.tma_stall(mask);
        act = cyc - g_st - t_st;
        stacks(k_idx, :) = [act, g_st, t_st] / 1000.0;
    end
    hb = bar(stacks, 'stacked');
    hb(1).FaceColor = [0.78 0.82 0.86]; hb(1).EdgeColor = 'none';
    hb(2).FaceColor = c_ref;             hb(2).EdgeColor = 'none';
    hb(3).FaceColor = c_e;               hb(3).EdgeColor = 'none';
    set(gca, 'XTickLabel', {'A''', 'B', 'C', 'D', 'E'});
    if b_idx == 1
        ylabel('Cycles at L32, BW=0.25 (\times 10^3)');
    end
    title(sprintf('THREADS\\_PER\\_BLOCK = %d', bs), 'FontWeight', 'bold');
    grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
    if b_idx == 2
        lg2 = legend({'Active / Fetch / Div', 'Global Mem Stall', 'TMA Stall'}, ...
            'Orientation', 'horizontal', 'Box', 'off');
        lg2.Layout.Tile = 'north';
    end
end
export_fig(fig2, out_dir, 'fig2_stall_breakdown');

%% Figure 3: H2 thread-count sweep (B_T = 2, 4, 8)
fig3 = figure('Units', 'inches', 'Position', [1 1 7.1 2.8], 'Color', 'w');
tl3 = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): Cycle reduction of E over min(B, C) (%)
nexttile;
configs = {1, 'default', '1w default', c_d, '-o';
           1, 'L32_BW025', '1w L32 BW0.25', c_e, '-s';
           2, 'L32_BW025', '2w L32 BW0.25', c_ref, '-^'};
hold on;
for c_idx = 1:size(configs, 1)
    w = configs{c_idx, 1};
    st = configs{c_idx, 2};
    pct = zeros(1, numel(bs_list));
    for b_idx = 1:numel(bs_list)
        bs = bs_list(b_idx);
        mB = grid_tbl.block_size == bs & grid_tbl.warps == w & strcmp(grid_tbl.setting, st) & strcmp(grid_tbl.kernel, 'B');
        mC = grid_tbl.block_size == bs & grid_tbl.warps == w & strcmp(grid_tbl.setting, st) & strcmp(grid_tbl.kernel, 'C');
        mE = grid_tbl.block_size == bs & grid_tbl.warps == w & strcmp(grid_tbl.setting, st) & strcmp(grid_tbl.kernel, 'E');
        best_sw = min(grid_tbl.cycles(mB), grid_tbl.cycles(mC));
        pct(b_idx) = 100.0 * (best_sw - grid_tbl.cycles(mE)) / best_sw;
    end
    plot(bs_list, pct, configs{c_idx, 5}, 'Color', configs{c_idx, 4}, 'LineWidth', 1.8, ...
        'MarkerFaceColor', configs{c_idx, 4}, 'DisplayName', configs{c_idx, 3});
end
set(gca, 'XTick', bs_list, 'XTickLabel', {'2 (8B/lane)', '4 (4B/lane)', '8 (2B/lane)'});
xlabel('THREADS\_PER\_BLOCK');
ylabel('E Speedup vs. Best SW (%)');
title('(a) TMA Advantage vs. Block Size', 'FontWeight', 'bold');
ylim([0 38]); grid on;
legend('Location', 'northeast', 'Box', 'off');

% Panel (b): Dynamic instruction counts (1w)
nexttile;
ins_mat = zeros(numel(bs_list), 4);
ins_kernels = {'B', 'C', 'D', 'E'};
ins_colors = {c_b, c_c, c_d, c_e};
for b_idx = 1:numel(bs_list)
    bs = bs_list(b_idx);
    for k_idx = 1:4
        mask = grid_tbl.block_size == bs & grid_tbl.warps == 1 ...
             & strcmp(grid_tbl.setting, 'default') & strcmp(grid_tbl.kernel, ins_kernels{k_idx});
        ins_mat(b_idx, k_idx) = grid_tbl.instructions(mask) / 1000.0;
    end
end
hb3 = bar(ins_mat, 'grouped');
for k_idx = 1:4
    hb3(k_idx).FaceColor = ins_colors{k_idx};
    hb3(k_idx).EdgeColor = 'none';
end
set(gca, 'XTickLabel', {'2', '4', '8'});
xlabel('THREADS\_PER\_BLOCK');
ylabel('Dynamic Instructions (\times 10^3)');
title('(b) Instruction Overhead by Block Size', 'FontWeight', 'bold');
grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
legend({'B (SW tiled)', 'C (SW DB)', 'D (TMA)', 'E (TMA DB)'}, 'Location', 'northeast', 'Box', 'off');
export_fig(fig3, out_dir, 'fig3_h2_threads_sweep');

%% Figure 4: TMA_SETUP_CYCLES sensitivity & bisection boundaries
fig4 = figure('Units', 'inches', 'Position', [1 1 7.1 2.9], 'Color', 'w');
tl4 = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Panel (a): L32_BW025 setup sweep (B_T=4, 1w & 2w)
nexttile; hold on;
curves = {'D', 1, '1w D (TMA)', c_d, '--o';
          'E', 1, '1w E (TMA DB)', c_e, '-o';
          'D', 2, '2w D (TMA)', c_b, '--s';
          'E', 2, '2w E (TMA DB)', c_ref, '-s'};
for idx = 1:size(curves, 1)
    m = setup_tbl.warps == curves{idx, 2} & strcmp(setup_tbl.setting, 'L32_BW025') ...
      & strcmp(setup_tbl.kernel, curves{idx, 1});
    [xs, ord] = sort(setup_tbl.setup_cycles(m));
    ys = setup_tbl.cycles(m); ys = ys(ord) / 1000.0;
    plot(xs, ys, curves{idx, 5}, 'Color', curves{idx, 4}, 'LineWidth', 1.6, ...
        'MarkerSize', 4, 'DisplayName', curves{idx, 3});
end
yline(40.618, ':', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.2, 'DisplayName', '1w C (40.6k)');
yline(38.068, '-.', 'Color', [0.1 0.1 0.1], 'LineWidth', 1.2, 'DisplayName', '2w C (38.1k)');
xline(170, ':', 'Color', [0.5 0.1 0.1], 'LineWidth', 1.2, 'HandleVisibility', 'off');
text(185, 29.5, 'Hopper ~170 cyc', 'FontSize', 8, 'Color', [0.5 0.1 0.1]);
xlabel('TMA\_SETUP\_CYCLES');
ylabel('Execution Cycles (\times 10^3)');
title('(a) Setup Sweep (B_T=4, L32 BW0.25)', 'FontWeight', 'bold');
xlim([0 1050]); ylim([28 80]); grid on;
legend('Location', 'northwest', 'Box', 'off', 'FontSize', 7.5);

% Panel (b): Bisection boundaries vs Hopper 170 cycles
nexttile;
regimes = {2, 1, 'default', '2L 1w def';
           2, 1, 'L32_BW025', '2L 1w L32';
           4, 1, 'default', '4L 1w def';
           4, 1, 'L32_BW025', '4L 1w L32';
           8, 1, 'default', '8L 1w def';
           8, 1, 'L32_BW025', '8L 1w L32';
           4, 2, 'default', '4L 2w def';
           4, 2, 'L32_BW025', '4L 2w L32'};
bmat = zeros(size(regimes, 1), 2);
for r = 1:size(regimes, 1)
    bs = regimes{r, 1}; w = regimes{r, 2}; st = regimes{r, 3};
    % Best SW at s=0
    cB = grid_tbl.cycles(grid_tbl.block_size==bs & grid_tbl.warps==w & strcmp(grid_tbl.setting,st) & strcmp(grid_tbl.kernel,'B'));
    cC = grid_tbl.cycles(grid_tbl.block_size==bs & grid_tbl.warps==w & strcmp(grid_tbl.setting,st) & strcmp(grid_tbl.kernel,'C'));
    best_ref = 'B'; if cC < cB, best_ref = 'C'; end
    for k_i = 1:2
        kn = 'D'; if k_i == 2, kn = 'E'; end
        m = bisect_tbl.block_size==bs & bisect_tbl.warps==w & strcmp(bisect_tbl.setting,st) ...
          & strcmp(bisect_tbl.kernel,kn) & strcmp(bisect_tbl.ref,best_ref);
        stt = bisect_tbl.status{m};
        if strcmp(stt, 'bracketed')
            bmat(r, k_i) = bisect_tbl.win_setup(m);
        elseif strcmp(stt, 'wins_through_1024')
            bmat(r, k_i) = 1024;
        else
            bmat(r, k_i) = 0;
        end
    end
end
hb4 = bar(bmat, 'grouped');
hb4(1).FaceColor = c_d; hb4(1).EdgeColor = 'none';
hb4(2).FaceColor = c_e; hb4(2).EdgeColor = 'none';
hold on;
yline(170, ':', 'Color', [0.5 0.1 0.1], 'LineWidth', 1.3);
set(gca, 'XTickLabel', regimes(:, 4), 'XTickLabelRotation', 25);
ylabel('Bisection Boundary (cycles)');
title('(b) Bisection Boundary vs. Best SW', 'FontWeight', 'bold');
ylim([0 1300]); grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
legend({'D vs. best SW', 'E vs. best SW', 'Hopper ~170'}, 'Location', 'northwest', 'Box', 'off', 'FontSize', 7.5);
export_fig(fig4, out_dir, 'fig4_setup_crossover');

%% Figure 5: Sky130A area and pre-route frequency progression (flat vs. banked)
fig5 = figure('Units', 'inches', 'Position', [1 1 7.1 2.75], 'Color', 'w');
tl5 = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
tags = {'baseline16_itdiv', 'shared64', 'tma_sb_w1', 'tma_sb_banked_w1', 'tma_sb_w2', 'tma_sb_banked_w2'};
xlabels = {'16b itdiv', '+Shared64', '+TMA 1w (flat)', '+TMA 1w (bank)', '+TMA 2w (flat)', '+TMA 2w (bank)'};
n_bars = numel(tags);
areas = zeros(1, n_bars); f_tt = zeros(1, n_bars); f_ss = zeros(1, n_bars); flops = zeros(1, n_bars);
for i = 1:n_bars
    m = strcmp(synth_tbl.tag, tags{i});
    areas(i) = synth_tbl.cell_area_um2(m) / 1000.0;
    f_tt(i)  = synth_tbl.tt_mhz(m);
    f_ss(i)  = synth_tbl.ss_mhz(m);
    flops(i) = synth_tbl.flops(m);
end

nexttile;
hb5 = bar(areas, 0.62);
hb5.FaceColor = 'flat';
hb5.CData = [c_ap; c_c; 0.49 0.77 0.70; c_e; 0.91 0.62 0.43; c_ref];
hb5.EdgeColor = 'none';
set(gca, 'XTickLabel', xlabels, 'XTickLabelRotation', 20);
ylabel('Synthesized Cell Area (\times 10^3 \mum^2)');
title('(a) sky130A Area & Flops', 'FontWeight', 'bold');
ylim([0 1050]); grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
for i = 1:n_bars
    text(i, areas(i) + 22, sprintf('%.0fk\n(%.1fk FF)', areas(i), flops(i)/1000.0), ...
        'HorizontalAlignment', 'center', 'FontSize', 7.0);
end

nexttile;
hb6 = bar([f_tt; f_ss]', 'grouped');
hb6(1).FaceColor = c_d;  hb6(1).EdgeColor = 'none';
hb6(2).FaceColor = c_ss; hb6(2).EdgeColor = 'none';
set(gca, 'XTickLabel', xlabels, 'XTickLabelRotation', 20);
ylabel('Pre-Route Frequency (MHz)');
title('(b) Pre-Route r2r Frequency', 'FontWeight', 'bold');
ylim([0 300]); grid on; set(gca, 'YGrid', 'on', 'XGrid', 'off');
legend({'tt (25°C, 1.80V)', 'ss (100°C, 1.60V)'}, 'Location', 'northeast', 'Box', 'off');
export_fig(fig5, out_dir, 'fig5_sky130_area_fmax');

fprintf('Saved 5 MATLAB figures to %s\n', out_dir);

function export_fig(fig, out_dir, name)
    exportgraphics(fig, fullfile(out_dir, [name '.pdf']), 'ContentType', 'vector');
    exportgraphics(fig, fullfile(out_dir, [name '.png']), 'Resolution', 300);
end
