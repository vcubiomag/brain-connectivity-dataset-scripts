%% ROI Beamformer (LCMV) -> ROI time courses (CSV) using FieldTrip templates (CLEAN FINAL)
% - Loads preprocessed EEGLAB .set (avg-ref)
% - Keeps continuous (converts if epoched)
% - Template headmodel + template sourcemodel (MNI, mm)
% - LCMV beamformer (fixed orientation + shrinkage regularization)
% - Extracts ROI sphere time courses (MNI coords in mm) and saves CSV + MAT
%
% Outputs: outdir\Data_hadimani_csv\subXX_clean_avgref_ROI_TimeCourses_LCMV.csv

clear; clc;

%% -------------------- PATHS YOU MUST SET --------------------
dataDir   = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Raw_data\Output30cols';
eeglabDir = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Main_Code\eeglab2024.2';
ftDir     = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Main_Code\fieldtrip-20240620';

roiFile   = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\ROI_FieldTrip_ready.csv';

outdir = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Raw_data\Source_ROI_Output';
csvdir = fullfile(outdir, 'Data_hadimani_csv');

if ~exist(outdir,'dir'), mkdir(outdir); end
if ~exist(csvdir,'dir'), mkdir(csvdir); end

addpath(dataDir);
addpath(eeglabDir);
addpath(ftDir);
ft_defaults;

%% -------------------- SUBJECT LIST (AUTO) --------------------
% Prefer auto-discovery to avoid typos/missing commas.
files = dir(fullfile(dataDir, 'sub*_clean_avgref.set'));
if isempty(files)
    error('No files found matching: %s', fullfile(dataDir,'sub*_clean_avgref.set'));
end
[~,ord] = sort(lower({files.name}));
files = files(ord);
subject_files = {files.name};

fprintf('Found %d subject .set files.\n', numel(subject_files));

%% -------------------- LOAD ROI DEFINITIONS --------------------
TROI = readtable(roiFile);
TROI.Properties.VariableNames = matlab.lang.makeValidName(TROI.Properties.VariableNames);

reqCols = {'node_name','MNI_X','MNI_Y','MNI_Z','Radius_mm'};
for c = 1:numel(reqCols)
    if ~ismember(reqCols{c}, TROI.Properties.VariableNames)
        error('ROI file missing required column: %s', reqCols{c});
    end
end

roiNames  = string(TROI.node_name);
roiCenter = [TROI.MNI_X, TROI.MNI_Y, TROI.MNI_Z];   % mm, MNI
roiRadMM  = TROI.Radius_mm;                             % mm
nROI      = numel(roiNames);

writetable(TROI, fullfile(csvdir, 'ROI_Metadata.csv'));

roiVarNames = matlab.lang.makeUniqueStrings( ...
    matlab.lang.makeValidName(cellstr(roiNames)), [], namelengthmax);

if numel(roiVarNames) ~= nROI
    error('ROI variable names mismatch: got %d, expected %d.', numel(roiVarNames), nROI);
end

%% -------------------- TEMPLATE MODELS (FIELDTRIP) --------------------
ftRoot = fileparts(which('ft_defaults'));

headmodelFile = fullfile(ftRoot, 'template', 'headmodel', 'standard_bem.mat');
if ~exist(headmodelFile,'file')
    error('Cannot find template headmodel: %s', headmodelFile);
end
tmp = load(headmodelFile);
headmodel = ft_convert_units(tmp.vol, 'mm');

sourcemodelFile = fullfile(ftRoot,'template','sourcemodel','standard_sourcemodel3d10mm.mat');
if ~exist(sourcemodelFile,'file')
    error('Cannot find template sourcemodel: %s', sourcemodelFile);
end
tmp = load(sourcemodelFile);
sourcemodel = ft_convert_units(tmp.sourcemodel, 'mm');

%% -------------------- MAIN LOOP --------------------
for iSub = 1:numel(subject_files)

    % ---------- Load subject (.set) ----------
    setPath = fullfile(dataDir, subject_files{iSub});
    EEG = pop_loadset('filename', setPath);
    EEG = eeg_checkset(EEG);
    subjTag = erase(subject_files{iSub}, '.set');

    fprintf('\n==== Subject: %s ====\n', subjTag);

    % ---------- Convert epoched -> continuous ----------
    if ndims(EEG.data) == 3 && EEG.trials > 1
        EEG = eeg_epoch2continuous(EEG);
        EEG = eeg_checkset(EEG);
    end

    % ---------- Ensure average reference (safe even if already) ----------
    EEG = pop_reref(EEG, []);
    EEG = eeg_checkset(EEG);

    % ---------- EEGLAB -> FieldTrip ----------
    dataFT = eeglab2fieldtrip(EEG, 'preprocessing', 'none');

    % ---------- Basic preprocessing for covariance ----------
    % (No 60 Hz notch here because Fs may be 100 in preprocessed data; avoid Nyquist problems)
    cfg = [];
    cfg.demean   = 'yes';
    cfg.bpfilter = 'yes';
    cfg.bpfreq   = [1 45];
    cfg.bsfilter = 'no';
    dataFT = ft_preprocessing(cfg, dataFT);

    % Force time vector column later
    tsec = dataFT.time{1}(:);
    Tn   = numel(tsec);

    % ---------- Build electrode struct from EEG.chanlocs ----------
    elec = eeglabChanlocs_to_ft_elec(EEG);
    elec = ft_convert_units(elec, 'mm');

    % ---------- Realign electrodes to template scalp ----------
    cfg = [];
    cfg.method    = 'project';
    cfg.elec      = elec;
    cfg.headshape = headmodel.bnd(1);  % scalp surface
    elec_aligned  = ft_electroderealign(cfg);
    elec_aligned  = ft_convert_units(elec_aligned, 'mm');

    % ---------- Leadfield ----------
    cfg = [];
    cfg.elec      = elec_aligned;
    cfg.headmodel = headmodel;
    cfg.grid      = sourcemodel;
    cfg.channel   = elec_aligned.label;
    cfg.normalize = 'yes';
    leadfield = ft_prepare_leadfield(cfg, dataFT);

    % ---------- Covariance ----------
    cfg = [];
    cfg.covariance       = 'yes';
    cfg.covariancewindow = 'all';
    tl = ft_timelockanalysis(cfg, dataFT);

    % ---------- LCMV Beamformer ----------
    cfg = [];
    cfg.method     = 'lcmv';
    cfg.grid       = leadfield;
    cfg.headmodel  = headmodel;
    cfg.elec       = elec_aligned;

    cfg.lcmv.fixedori     = 'yes';
    cfg.lcmv.lambda       = '5%';
    cfg.lcmv.projectnoise = 'yes';
    cfg.lcmv.keepfilter   = 'yes';
    cfg.lcmv.keepmom      = 'yes';

    source = ft_sourceanalysis(cfg, tl);

    % ---------- (Optional) quick check: mom lengths ----------
    momLens = [];
    for k = 1:numel(source.avg.mom)
        if ~isempty(source.avg.mom{k})
            momLens(end+1) = numel(source.avg.mom{k}); %#ok<AGROW>
            if numel(momLens) >= 10, break; end
        end
    end
    fprintf('Time points: dataFT=%d, example mom lengths=%s\n', Tn, mat2str(unique(momLens)));

    % ---------- Extract ROI time courses ----------
    % roiTC is [nROI x T]
    roiTC = nan(nROI, Tn);

    gridPos = source.pos;     % [Ngrid x 3] mm
    inside  = source.inside;
    if islogical(inside)
        insideIdx = find(inside);
    else
        insideIdx = inside(:);
    end
    posIn = gridPos(insideIdx,:);

    for r = 1:nROI
        c0  = roiCenter(r,:);
        rad = roiRadMM(r);

        d = vecnorm(posIn - c0, 2, 2);
        useLocal = insideIdx(d <= rad);

        if isempty(useLocal)
            [~, kmin] = min(d);
            useLocal = insideIdx(kmin);
        end

        moms = [];
        for kk = 1:numel(useLocal)
            m = source.avg.mom{useLocal(kk)};
            if ~isempty(m)
                moms = [moms; m(:).']; %#ok<AGROW>
            end
        end

        if ~isempty(moms)
            roiTC(r,:) = mean(moms, 1);
        else
            roiTC(r,:) = nan(1, Tn);
        end
    end

    % ---------- Defensive alignment (prevents horzcat errors) ----------
    if size(roiTC,2) ~= Tn
        warning('roiTC time length (%d) != tsec length (%d). Cropping to min length.', size(roiTC,2), Tn);
        L = min(size(roiTC,2), Tn);
        roiTC = roiTC(:,1:L);
        tsec  = tsec(1:L);
        Tn    = L;
    end

    % Ensure numeric and correct shapes for concatenation
    tsec  = tsec(:);             % [T x 1]
    roiTC = double(roiTC);       % [nROI x T]
    assert(size(roiTC,2) == numel(tsec), 'Final size mismatch: roiTC and tsec.');

    % ---------- Export CSV: Time + ROI columns ----------
    Tout = array2table([tsec, roiTC.'], 'VariableNames', [{'Time_s'}; roiVarNames]);
    outCSV = fullfile(csvdir, sprintf('%s_ROI_TimeCourses_LCMV.csv', subjTag));
    writetable(Tout, outCSV);

    % ---------- Save MAT ----------
    outMAT = fullfile(csvdir, sprintf('%s_ROI_TimeCourses_LCMV.mat', subjTag));
    save(outMAT, 'roiTC','tsec','roiNames','roiCenter','roiRadMM', ...
                 'subjTag','headmodelFile','sourcemodelFile','-v7.3');

    fprintf('Saved ROI CSV + MAT for %s\n', subjTag);

end

fprintf('\nDONE. All outputs in:\n%s\n', csvdir);

%% ===================== HELPER FUNCTIONS =====================
function elec = eeglabChanlocs_to_ft_elec(EEG)
% Build FieldTrip elec struct from EEGLAB chanlocs (X/Y/Z in mm)

    if ~isfield(EEG,'chanlocs') || isempty(EEG.chanlocs)
        error('EEG.chanlocs missing.');
    end

    labels = {EEG.chanlocs.labels};
    X = [EEG.chanlocs.X]';
    Y = [EEG.chanlocs.Y]';
    Z = [EEG.chanlocs.Z]';

    if any(isnan(X)) || any(isnan(Y)) || any(isnan(Z))
        error('Some EEG.chanlocs X/Y/Z are NaN. Fix chanlocs before source analysis.');
    end

    elec = [];
    elec.label   = labels(:);
    elec.chanpos = [X Y Z];
    elec.elecpos = elec.chanpos;
    elec.unit    = 'mm';
end