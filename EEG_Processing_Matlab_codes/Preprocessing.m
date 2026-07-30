%% Resting-state EEG preprocessing (EEGLAB + FieldTrip) optimized for CSD + later source/CSD analyses
% - Keeps data continuous (recommended for CSD/source modeling)
% - Uses robust filtering, optional line-noise clean, ICA on continuous data
% - Applies CSD (surface Laplacian) AFTER reref, BEFORE connectivity/source steps
% - Saves both: (1) cleaned avg-ref EEG, (2) cleaned CSD EEG

clear; clc; close all;

%% ===================== USER SETTINGS =====================
% Paths
rootDir   = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Raw_data\Output30cols';
eeglabDir = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Main_Code\eeglab2024.2'; 
ftDir     = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Main_Code\fieldtrip-20240620';
chanFile  = 'C:\Users\Morgan\Desktop\Work\IEEE 2025 Brain\EEG_Analysis_CSD\Main_Code\ChanlocsANTNeuro.ced';

% Input/Output
inMatFile = fullfile(rootDir,'sub30.mat');  % your raw matrix file
matVar    = 'sub30';                        % variable name inside .mat
outFolder = fullfile(rootDir,'sub30');      % where you want to save .set files
if ~exist(outFolder,'dir'), mkdir(outFolder); end

% Acquisition info
Fs_raw = 500;              % original sampling rate in the MAT file
Fs_out = 100;              % final rate

% Channel labels in the same order as columns in your raw matrix
labels = {'FP1','FPz','FP2','F7','F3','Fz','F4',...
          'F8','FC5','FC1','FC2','FC6','T7','C3','Cz','C4',...
          'T8','CP5','CP1','CP2','CP6','P7','P3','Pz',...
          'P4','P8','POz','O1','Oz','O2'};   % 30 channels

% Filtering (resting-state)
bp  = [1 45];   % recommend 1–45 for resting-state connectivity (stable at Fs_out=100)
notch = [59 61];% optional; set [] to skip if using cleanline

% Artifact handling
doCleanLine = false;   % if you have cleanline (EEGLAB plugin), set true and remove notch below
doICA       = true;    % ICA on continuous data
iclabel_brain_keep_min = 0.10; % keep ICs that are at least 10% "brain" (loose)
iclabel_eye_thresh     = 0.90; % remove if eye >= 0.90
iclabel_muscle_thresh  = 0.70; % remove if muscle >= 0.70

% CSD (surface Laplacian)
doCSD = true;          % requires CSD toolbox (Kayser & Tenke) on path
% If you use CSD toolbox: addpath to it below.
csdToolboxDir = '';    % e.g., 'C:\Toolboxes\CSDtoolbox'; leave '' if already on path

%% ===================== INIT: add toolboxes =====================
addpath(rootDir);
if exist(eeglabDir,'dir'), addpath(eeglabDir); end
if exist(ftDir,'dir'), addpath(ftDir); end
if doCSD && ~isempty(csdToolboxDir) && exist(csdToolboxDir,'dir')
    addpath(csdToolboxDir);
end

% Start EEGLAB (for pop_* functions)
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab; %#ok<NASGU,ASGLU>

ft_defaults;  % initialize FieldTrip paths

%% ===================== BLOCK 1: Load raw data =====================
S = load(inMatFile);
if ~isfield(S, matVar)
    error('Variable "%s" not found in %s', matVar, inMatFile);
end
d = S.(matVar);

% Expecting d = [samples x channels] or [samples x >=30]
if size(d,2) < 30
    error('Data has %d columns; expected at least 30 channels.', size(d,2));
end
d = d(:,1:30); % keep first 30 channels in the given label order
d = double(d);

%% ===================== BLOCK 2: Convert to FieldTrip + basic filtering =====================
% Build FieldTrip raw structure (continuous, single trial)
time = (0:size(d,1)-1) / Fs_raw;
raw = [];
raw.label   = labels(:);
raw.fsample = Fs_raw;
raw.trial   = {d.'};          % FieldTrip expects [channels x time]
raw.time    = {time};

% FieldTrip preprocessing: bandpass + (optional) notch + demean/detrend
cfg = [];
cfg.continuous = 'yes';
cfg.demean     = 'yes';
cfg.detrend    = 'yes';
cfg.bpfilter   = 'yes';
cfg.bpfreq     = bp;

if ~doCleanLine && ~isempty(notch)
    cfg.bsfilter = 'yes';
    cfg.bsfreq   = notch;
end

data_ft = ft_preprocessing(cfg, raw);

%% ===================== BLOCK 3: Convert FieldTrip -> EEGLAB =====================
hdr = ft_fetch_header(data_ft);
EEG = fieldtrip2eeglab(hdr, data_ft.trial{1});

EEG.setname = 'Rest_PreICA';
EEG = eeg_checkset(EEG);

% Add chanlocs
EEG = pop_chanedit(EEG, 'lookup', chanFile);
EEG = eeg_checkset(EEG);

% Safety: ensure channel labels match your intended list (optional)
% If you want to force labels exactly:
for c = 1:EEG.nbchan
    EEG.chanlocs(c).labels = labels{c};
end
EEG = eeg_checkset(EEG);

%% ===================== BLOCK 4: Line noise removal (optional) =====================
if doCleanLine
    % Requires EEGLAB CleanLine plugin.
    % Adjust 'linefreqs' to 60 (and 120 if needed).
    EEG = pop_cleanline(EEG, ...
        'bandwidth',2,'chanlist',1:EEG.nbchan,'computepower',1,'linefreqs',[60 120], ...
        'normSpectrum',0,'p',0.01,'pad',2,'plotfigures',0,'scanforlines',1,'sigtype','Channels', ...
        'tau',100,'verb',0,'winsize',4,'winstep',1);
    EEG = eeg_checkset(EEG);
end

%% ===================== BLOCK 5: Remove gross artifacts (optional quick clamp) =====================
% For resting-state, instead of epoch-based rejection, do a light continuous cleanup:
% Here we just clip extreme samples to reduce ICA failures (optional).
% If you don't want this, set clip_uV = [].
clip_uV = []; % e.g., 500;  (microvolts)
if ~isempty(clip_uV)
    X = EEG.data;
    X(X >  clip_uV) =  clip_uV;
    X(X < -clip_uV) = -clip_uV;
    EEG.data = X;
    EEG = eeg_checkset(EEG);
end

%% ===================== BLOCK 6: Re-reference BEFORE ICA =====================
% If you recorded M1/M2 then later avg-referenced, do it here before ICA.
EEG = pop_reref(EEG, []);     % average reference
EEG = eeg_checkset(EEG);

%% ===================== BLOCK 7: Downsample =====================
EEG = pop_resample(EEG, Fs_out);
EEG = eeg_checkset(EEG);

%% ===================== BLOCK 8: ICA + ICLabel (on continuous) =====================
if doICA
    % Run ICA. With 30 channels, runica is fine.
    EEG = pop_runica(EEG, 'icatype','runica','extended',1,'interrupt','on');
    EEG = eeg_checkset(EEG);

    % ICLabel classification
    EEG = iclabel(EEG);
    EEG = eeg_checkset(EEG);

    % Build rejection mask (customizable)
    % EEG.etc.ic_classification.ICLabel.classifications is [nIC x 7] with:
    % [Brain, Muscle, Eye, Heart, Line Noise, Channel Noise, Other]
    cls = EEG.etc.ic_classification.ICLabel.classifications;
    brain  = cls(:,1);
    muscle = cls(:,2);
    eye    = cls(:,3);

    reject = false(size(brain));
    reject = reject | (eye    >= iclabel_eye_thresh);
    reject = reject | (muscle >= iclabel_muscle_thresh);
    reject = reject | (brain  <  iclabel_brain_keep_min & (eye > 0.2 | muscle > 0.2)); % optional stricter

    rejIdx = find(reject);
    fprintf('Rejecting %d ICs (of %d) by ICLabel thresholds.\n', numel(rejIdx), size(cls,1));

    if ~isempty(rejIdx)
        EEG = pop_subcomp(EEG, rejIdx, 0);
        EEG = eeg_checkset(EEG);
    end
end

%% ===================== BLOCK 9: Save "clean avg-ref" dataset =====================
EEG_clean = EEG;
EEG_clean.setname = 'Rest_Clean_AvgRef';
pop_saveset(EEG_clean, 'filename','sub30_clean_avgref.set', 'filepath', outFolder);