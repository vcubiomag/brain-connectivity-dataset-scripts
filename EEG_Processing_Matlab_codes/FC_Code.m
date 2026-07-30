%% ROI-level Static + Dynamic FC from LCMV ROI time courses (FINAL + NaN/Inf handling)
% Outputs:
%   - Static FC matrices (wPLI, oAEC) per band
%   - Dynamic FC tensors (wPLI, oAEC) per band using sliding windows
%   - Summary outputs (mean/var matrices, state occupancy)
%   - Ranked edge tables + CSV exports + PNG masked heatmaps
%
% Key fix:
%   - Automatically DROPS any ROI columns containing ANY non-finite values (NaN/Inf)
%     (e.g., ROIs that failed extraction in LCMV and are all-NaN).
%   - Logs dropped ROIs per subject to a CSV.

clear; clc;

%% ===================== USER SETTINGS =====================
roiCsvDir = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Raw_data\Source_ROI_Output';
outDir    = fullfile(roiCsvDir, 'FC_Results');
if ~exist(outDir,'dir'), mkdir(outDir); end

% Which subjects? (use wildcard)
roiFiles = dir(fullfile(roiCsvDir, '*_ROI_TimeCourses_LCMV.csv'));
if isempty(roiFiles)
    error('No ROI CSV files found in: %s', roiCsvDir);
end

% Frequency bands (Hz) — alpha included; no explicit mu band
bands = struct( ...
    'name', {'theta','alpha','beta','broad'}, ...
    'fr',   {[4 8],   [8 13],  [13 30], [1 45]});   % "broad" must be <= ~Fs/2

% Dynamic FC window parameters (4s window, stride = 1/8 window)
winLenSec = 4.0;
stepSec   = winLenSec/8;  % 0.5 s

% Top edges to show in masked heatmaps
topK_edges = 20;

% State model (optional): cluster window FC into K states
doStates = true;
Kstates  = 4;  % try 3–6

% If too many ROIs get dropped, skip subject
minROIsToKeep = 10;

% Log dropped ROIs
dropLog = table(string([]), string([]), 'VariableNames', {'Subject','DroppedROI'});

%% ===================== MAIN LOOP =====================
for fidx = 1:numel(roiFiles)

    inCsv = fullfile(roiFiles(fidx).folder, roiFiles(fidx).name);
    [~, subjTag] = fileparts(inCsv);
    subjTag = erase(subjTag, '_ROI_TimeCourses_LCMV');

    fprintf('\n==== %s ====\n', subjTag);

    % ---------- Load ROI time courses ----------
    T = readtable(inCsv);

    if ~ismember('Time_s', T.Properties.VariableNames)
        error('CSV missing Time_s column: %s', inCsv);
    end

    tsec = T.Time_s(:);
    roiVarNames = setdiff(string(T.Properties.VariableNames), "Time_s", 'stable');
    X = T{:, roiVarNames};     % [N x nROI]
    X = double(X);

    % basic checks
    [N, nROI] = size(X);
    if nROI ~= 30
        warning('%s: expected 30 ROIs but found %d. Proceeding anyway.', subjTag, nROI);
    end

    % infer Fs from time
    dt = median(diff(tsec));
    Fs = 1/dt;
    fprintf('N=%d samples, nROI=%d, Fs≈%.3f Hz\n', N, nROI, Fs);

    % ---------- Drop ROIs with any non-finite values ----------
    % This fixes filtfilt error: "Expected input to be finite."
    goodROI = all(isfinite(X), 1);           % 1 x nROI
    if ~all(goodROI)
        dropped = roiVarNames(~goodROI);
        fprintf('Dropping %d ROIs with non-finite values:\n', numel(dropped));
        disp(dropped(:));

        % log
        dropLog = [dropLog; table(repmat(string(subjTag), numel(dropped), 1), dropped(:), ...
            'VariableNames', {'Subject','DroppedROI'})]; %#ok<AGROW>

        % apply drop
        X = X(:, goodROI);
        roiVarNames = roiVarNames(goodROI);
        nROI = size(X,2);
    end

    if nROI < minROIsToKeep
        warning('%s: only %d ROIs remain after dropping. Skipping subject.', subjTag, nROI);
        continue;
    end

    % remove DC
    X = X - mean(X,1);

    % output subject folder
    subjOut = fullfile(outDir, subjTag);
    if ~exist(subjOut,'dir'), mkdir(subjOut); end

    % ---------- per band ----------
    for b = 1:numel(bands)

        bandName = bands(b).name;
        fr = bands(b).fr;     % fr is [f1 f2]
        f1 = max(1, fr(1));
        f2 = fr(2);
        % cap to valid band for Fs
        nyq = Fs/2;
        f2 = min(f2, nyq - 1e-3); % keep strictly < nyq

        if f2 <= f1 || f1 <= 0
            warning('%s: band %s invalid for Fs=%.3f. Skipping.', subjTag, bandName, Fs);
            continue;
        end

        fprintf('--- Band %s [%.2f %.2f] Hz ---\n', bandName, f1, f2);

        % ===== Bandpass filter (zero-phase) =====
        [bb, aa] = butter(4, [f1 f2]/(Fs/2), 'bandpass');
        Xb = filtfilt(bb, aa, X);       % [N x nROI]

        % ===== Analytic signal =====
        Z = hilbert(Xb);                % [N x nROI], complex

        % ===================== STATIC FC =====================
        wPLI_static = wpli_from_analytic(Z);            % [nROI x nROI]
        oAEC_static = oaec_from_analytic(Z);            % [nROI x nROI]

        % Save static matrices as CSV
        write_matrix_csv(wPLI_static, roiVarNames, fullfile(subjOut, sprintf('%s_wPLI_static_%s.csv', subjTag, bandName)));
        write_matrix_csv(oAEC_static, roiVarNames, fullfile(subjOut, sprintf('%s_oAEC_static_%s.csv', subjTag, bandName)));

        % Masked heatmaps (topK by abs connectivity)
        save_masked_heatmap(wPLI_static, roiVarNames, topK_edges, ...
            sprintf('%s wPLI static (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_wPLI_static_%s_top%d.png', subjTag, bandName, topK_edges)));

        save_masked_heatmap(oAEC_static, roiVarNames, topK_edges, ...
            sprintf('%s oAEC static (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_oAEC_static_%s_top%d.png', subjTag, bandName, topK_edges)));

        % Ranked edge tables (absolute sorting)
        write_edge_table(wPLI_static, roiVarNames, fullfile(subjOut, sprintf('%s_wPLI_edges_static_%s.csv', subjTag, bandName)));
        write_edge_table(oAEC_static, roiVarNames, fullfile(subjOut, sprintf('%s_oAEC_edges_static_%s.csv', subjTag, bandName)));

        % ===================== DYNAMIC FC (sliding windows) =====================
        win  = round(winLenSec * Fs);
        hop  = round(stepSec * Fs);

        nWin = floor((N - win)/hop) + 1;
        if nWin < 2
            warning('%s: too short for dynamic windows in %s band. Skipping dFC.', subjTag, bandName);
            continue;
        end

        wPLI_dyn = zeros(nROI, nROI, nWin, 'single');
        oAEC_dyn = zeros(nROI, nROI, nWin, 'single');

        for w = 1:nWin
            idx = (w-1)*hop + (1:win);
            Zw = Z(idx, :); % [win x nROI]
            wPLI_dyn(:,:,w) = single(wpli_from_analytic(Zw));
            oAEC_dyn(:,:,w) = single(oaec_from_analytic(Zw));
        end

        % Summaries
        wPLI_mean = mean(wPLI_dyn, 3);
        wPLI_var  = var(wPLI_dyn, 0, 3);

        oAEC_mean = mean(oAEC_dyn, 3);
        oAEC_var  = var(oAEC_dyn, 0, 3);

        % Save summary matrices
        write_matrix_csv(wPLI_mean, roiVarNames, fullfile(subjOut, sprintf('%s_wPLI_dFC_mean_%s.csv', subjTag, bandName)));
        write_matrix_csv(wPLI_var,  roiVarNames, fullfile(subjOut, sprintf('%s_wPLI_dFC_var_%s.csv', subjTag, bandName)));
        write_matrix_csv(oAEC_mean, roiVarNames, fullfile(subjOut, sprintf('%s_oAEC_dFC_mean_%s.csv', subjTag, bandName)));
        write_matrix_csv(oAEC_var,  roiVarNames, fullfile(subjOut, sprintf('%s_oAEC_dFC_var_%s.csv', subjTag, bandName)));

        % Masked plots: show ONLY topK edges based on |mean connectivity|
        save_masked_heatmap(wPLI_mean, roiVarNames, topK_edges, ...
            sprintf('%s wPLI dFC mean (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_wPLI_dFC_mean_%s_top%d.png', subjTag, bandName, topK_edges)));

        save_masked_heatmap(wPLI_var, roiVarNames, topK_edges, ...
            sprintf('%s wPLI dFC var (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_wPLI_dFC_var_%s_top%d.png', subjTag, bandName, topK_edges)));

        save_masked_heatmap(oAEC_mean, roiVarNames, topK_edges, ...
            sprintf('%s oAEC dFC mean (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_oAEC_dFC_mean_%s_top%d.png', subjTag, bandName, topK_edges)));

        save_masked_heatmap(oAEC_var, roiVarNames, topK_edges, ...
            sprintf('%s oAEC dFC var (%s)', subjTag, bandName), ...
            fullfile(subjOut, sprintf('%s_oAEC_dFC_var_%s_top%d.png', subjTag, bandName, topK_edges)));

        % Optional: state occupancy from window FC (vectorized upper triangle) using wPLI
        if doStates
            U = triu(true(nROI),1);
            feats = zeros(nWin, nnz(U)); % windows x edges
            for w = 1:nWin
                M = double(wPLI_dyn(:,:,w));
                feats(w,:) = M(U);
            end

            opts = statset('MaxIter', 2000);
            [idxState, C] = kmeans(feats, Kstates, 'Replicates', 20, 'Options', opts);

            occ = accumarray(idxState, 1, [Kstates 1]) / nWin;  % occupancy
            Tocc = table((1:Kstates).', occ, 'VariableNames', {'State','Occupancy'});
            writetable(Tocc, fullfile(subjOut, sprintf('%s_wPLI_state_occupancy_%s.csv', subjTag, bandName)));

            % Save state centroids as matrices
            for s = 1:Kstates
                Ms = nan(nROI);
                Ms(U) = C(s,:);
                Ms = Ms + Ms.'; % symmetric
                write_matrix_csv(Ms, roiVarNames, fullfile(subjOut, sprintf('%s_wPLI_state%d_%s.csv', subjTag, s, bandName)));
            end
        end

        % Save MAT (for later modeling)
        save(fullfile(subjOut, sprintf('%s_FC_%s.mat', subjTag, bandName)), ...
            'Fs','tsec','roiVarNames','bands','b', ...
            'wPLI_static','oAEC_static', ...
            'wPLI_dyn','oAEC_dyn', ...
            'wPLI_mean','wPLI_var','oAEC_mean','oAEC_var', ...
            'winLenSec','stepSec','topK_edges','Kstates','-v7.3');

    end % bands

    % Write drop log per subject too
    if ~isempty(dropLog)
        writetable(dropLog, fullfile(outDir, 'DroppedROIs_Log.csv'));
    end

end % subjects

fprintf('\nDONE. Results saved in:\n%s\n', outDir);

%% ===================== FUNCTIONS =====================

function W = wpli_from_analytic(Z)
% Z: [T x n] analytic signals
% wPLI between i,j computed via imag(Zi*conj(Zj))
    [~, n] = size(Z);
    W = zeros(n,n);
    for i = 1:n
        zi = Z(:,i);
        for j = i+1:n
            zj = Z(:,j);
            imx = imag(zi .* conj(zj));
            num = abs(mean(imx));
            den = mean(abs(imx)) + eps;
            val = num/den;
            W(i,j) = val; W(j,i) = val;
        end
    end
end

function A = oaec_from_analytic(Z)
% Orthogonalized amplitude envelope correlation (pairwise)
    [~, n] = size(Z);
    A = zeros(n,n);
    env = abs(Z); % [T x n]
    for i = 1:n
        zi = Z(:,i);
        abszi = abs(zi) + eps;
        env_i = env(:,i);
        for j = i+1:n
            zj = Z(:,j);

            % orthogonalize zj w.r.t zi
            zj_orth = imag(zj .* conj(zi)) ./ abszi;
            env_j = abs(zj_orth);
            r1 = corr(env_i, env_j, 'Rows','pairwise');

            % orthogonalize zi w.r.t zj (symmetrize)
            abszj = abs(zj) + eps;
            zi_orth = imag(zi .* conj(zj)) ./ abszj;
            env_i2 = abs(zi_orth);
            env_j2 = env(:,j);
            r2 = corr(env_i2, env_j2, 'Rows','pairwise');

            Aij = (r1 + r2)/2;
            A(i,j) = Aij; A(j,i) = Aij;
        end
    end
end

function write_matrix_csv(M, labels, outCsv)
    labelsCell = cellstr(labels);
    varNames   = matlab.lang.makeUniqueStrings(matlab.lang.makeValidName(labelsCell), [], namelengthmax);
    T = array2table(M, 'VariableNames', varNames, 'RowNames', labelsCell);
    writetable(T, outCsv, 'WriteRowNames', true);
end

function write_edge_table(M, labels, outCsv)
% Robust edge table writer (never crashes on length mismatch)
% Output: ROI1 ROI2 Value AbsValue (sorted by AbsValue desc)

    M = double(M);
    [n1,n2] = size(M);
    if n1 ~= n2
        error('Connectivity matrix must be square. Got %dx%d.', n1, n2);
    end
    n = n1;

    % labels -> string column, align to n
    labels = string(labels(:));   % force column
    if numel(labels) ~= n
        warning('Label count (%d) != matrix size (%d). Truncating to min.', numel(labels), n);
        L = min(numel(labels), n);
        labels = labels(1:L);
        M = M(1:L, 1:L);
        n = L;
    end

    % Upper triangle
    U = triu(true(n),1);
    [I,J] = find(U);
    vals = M(U);

    % Build columns (force column vectors)
    ROI1 = labels(I); ROI1 = ROI1(:);
    ROI2 = labels(J); ROI2 = ROI2(:);
    Value = vals(:);
    AbsValue = abs(Value);

    % FINAL safety: if anything is off, truncate to min length
    L = min([numel(ROI1), numel(ROI2), numel(Value), numel(AbsValue)]);
    if any([numel(ROI1), numel(ROI2), numel(Value), numel(AbsValue)] ~= L)
        warning('Edge-table length mismatch detected. Truncating all to %d rows.', L);
        ROI1 = ROI1(1:L);
        ROI2 = ROI2(1:L);
        Value = Value(1:L);
        AbsValue = AbsValue(1:L);
    end

    Tabs = table(ROI1, ROI2, Value, AbsValue, ...
        'VariableNames', {'ROI1','ROI2','Value','AbsValue'});

    Tabs = sortrows(Tabs, 'AbsValue', 'descend');
    writetable(Tabs, outCsv);
end

function save_masked_heatmap(M, labels, topK, ttl, outPng)
% mask all but topK absolute edges (upper triangle), then plot
    n = numel(labels);
    U = triu(true(n),1);
    v = M(U);
    [~, ord] = sort(abs(v), 'descend');
    keep = false(size(v));
    keep(ord(1:min(topK,numel(ord)))) = true;

    maskU = false(n);
    maskU(U) = keep;
    mask = maskU | maskU.';

    Mm = M;
    Mm(~mask) = NaN;

    fig = figure('Color','w','Position',[100 100 1000 850]);
    ax = axes(fig);
    imagesc(ax, Mm);
    set(ax,'Color',[1 1 1]); % white background
    colormap(ax, parula); colorbar;
    axis(ax,'square');

    lbl = cellstr(labels);
    set(ax,'XTick',1:n,'XTickLabel',lbl,'XTickLabelRotation',90);
    set(ax,'YTick',1:n,'YTickLabel',lbl);

    % NaN -> transparent
    hImg = get(ax,'Children');
    if ~isempty(hImg) && isgraphics(hImg(1), 'image')
        set(hImg(1),'AlphaData',~isnan(Mm));
    end

    title(ax, ttl, 'Interpreter','none');
    exportgraphics(fig, outPng, 'Resolution',300);
    close(fig);
end