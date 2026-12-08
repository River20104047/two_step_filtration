%% TWO_STEP_DEPLETION  
% Capture efficiency and initial abundance from a
% depletion experiment with a toothed dredge: traditional model (TM),
% separate model (SM) and two-step filtration joint model (JM).
%   Models
%     Patch model: expected catch of transect i
%         mu_i = e * D0 * S_i(e),   S_i(e) = sum_j a_ij (1 - e)^(j-1),
%     where a_ij is the area of transect i swept for the j-th time.
%     TM : patch model fitted separately to the tooth-bar, cod-end and pooled
%          catches by least squares; 95% Wald interval on the natural scale
%          (may pass 0 or 1).
%     SM : the same separate fits by maximum likelihood with 0 <= e <= 1 and
%          D0 > 0 (error model below); 95% parametric bootstrap interval.
%     JM : tooth bars and cod-end as two filters in sequence, fitted jointly:
%          muT_i = eT * D0 * S_i(eW)
%          muN_i = eN * (1 - eT) * D0 * S_i(eW)
%          eW    = eT + eN * (1 - eT)        (whole gear)
%          eT = tooth-bar efficiency; eN = conditional cod-end efficiency for
%          items that pass the tooth bars; 95% parametric bootstrap interval.
%
%   Inputs (see the README sheet of each file)
%     catch_counts.xlsx : sheets Tooth and Codend; one row per transect in
%                         time order, one column per category
%     swept_area.xlsx   : sheet A; a_ij (m^2), one row per transect, one
%                         column per sweep number j
%
%   Outputs (folder "output")
%     results_<category>.xlsx  estimates and 95% intervals of all models
%     Fig_<category>.png       observed and fitted catches (SM and JM)
%
%   Needs: MATLAB R2021a or later; Statistics and Machine Learning Toolbox;
%   Parallel Computing Toolbox

% Prepare workspace
clear; close all; clc;

%% ======================= Settings =======================
category    = 'Organism (total)';   % category to analyse: a column name in catch_counts.xlsx,
                                    % e.g. 'Organism (total)' or 'Litter (total)'; 'all' = every column
countFile   = 'catch_counts.xlsx';  % catches (sheets Tooth, Codend)
areaFile    = 'swept_area.xlsx';    % swept-area matrix (sheet A)
errModel    = 'negbin';             % error model of the SM and JM: 'negbin' or 'normal'
B           = 5000;                 % bootstrap data sets per fit (200 for a quick trial)
seed        = 20261122;             % random seed
useParallel = true;                 % parallel bootstrap if the toolbox is installed
makeFigures = true;                 % figures of observed and fitted catches
%% ========================================================

here   = fileparts(mfilename('fullpath'));
if isempty(here), here = pwd; end
outDir = fullfile(here, 'output');
if ~exist(outDir, 'dir'), mkdir(outDir); end
assert(any(strcmp(errModel, {'negbin', 'normal'})), 'errModel must be ''negbin'' or ''normal''.');
tAll = tic;

%% 1. Read the data
Tt = readtable(fullfile(here, countFile), 'Sheet', 'Tooth',  'VariableNamingRule', 'preserve');
Nt = readtable(fullfile(here, countFile), 'Sheet', 'Codend', 'VariableNamingRule', 'preserve');
cats = Tt.Properties.VariableNames(2:end);            % first column = transect
assert(isequal(cats, Nt.Properties.VariableNames(2:end)), 'Sheets Tooth and Codend must have the same columns.');
CT = Tt{:, 2:end}; CN = Nt{:, 2:end};
if ~strcmpi(category, 'all')
    k = find(strcmpi(cats, category));
    assert(~isempty(k), 'Category "%s" not found. Available: %s, or ''all''.', category, strjoin(cats, ', '));
    cats = cats(k); CT = CT(:, k); CN = CN(:, k);
end
n  = size(CT, 1);
A  = readmatrix(fullfile(here, areaFile), 'Sheet', 'A', 'Range', 'B2');
A(isnan(A)) = 0;
assert(size(A, 1) == n, 'The swept-area matrix (%d rows) and the catches (%d transects) differ.', size(A, 1), n);
A = A(:, 1:min(size(A, 2), n));
fprintf('%d transects, %d categories, error model %s, B = %d\n', n, numel(cats), errModel, B);

nWorkers = 0;
if useParallel && ~isempty(ver('parallel'))
    pool = gcp('nocreate');
    if isempty(pool), pool = parpool; end
    nWorkers = pool.NumWorkers;
end

%% 2. Fit and bootstrap each category
fitNames = {'Tooth', 'Codend', 'Pooled'};
rows = {};
fits = struct();
for c = 1:numel(cats)
    cT = CT(:, c); cN = CN(:, c);
    series = {cT, cN, cT + cN};
    fits(c).SM = cell(1, 3); fits(c).JM = [];
    fprintf('\n%s (tooth %d, cod-end %d)\n', cats{c}, sum(cT), sum(cN));

    % --- TM and SM: separate fits
    for f = 1:3
        D = struct('c', series{f}, 'A', A);
        if sum(series{f}) == 0
            rows{end+1} = empty_rows(cats{c}, 'TM', fitNames{f}, {'e', 'D0'}, 'Not estimable: zero catch.'); 
            rows{end+1} = empty_rows(cats{c}, 'SM', fitNames{f}, {'e', 'D0'}, 'Not estimable: zero catch.'); 
            continue;
        end
        % TM: least squares (= Normal maximum likelihood) with the published Wald interval
        FT = fit_model(D, struct('type', 'separate', 'err', 'normal'));
        rows{end+1} = tm_rows(cats{c}, fitNames{f}, FT); 
        % SM: selected error model, bootstrap interval
        mS = struct('type', 'separate', 'err', errModel);
        FS = fit_model(D, mS);
        BS = [];
        if FS.ok && ~any(FS.atLower)
            BS = boot_fit(FS, D, mS, B, seed + 100 * c + f, nWorkers);
        end
        rows{end+1} = boot_rows(cats{c}, 'SM', fitNames{f}, FS, BS); 
        fits(c).SM{f} = FS;
        fprintf('  SM %-6s e = %.3f\n', fitNames{f}, FS.e);
    end

    % --- JM: joint fit
    D = struct('cT', cT, 'cN', cN, 'A', A);
    mJ = struct('type', 'joint', 'err', errModel);
    if sum(cT) == 0 || sum(cN) == 0
        rows{end+1} = empty_rows(cats{c}, 'JM', 'Joint', {'eT', 'eN', 'eW', 'D0'}, ...
            'Not estimable: eT and eN need catches from both gear parts.'); 
    else
        FJ = fit_model(D, mJ);
        BS = [];
        if FJ.ok && ~any(FJ.atLower)
            BS = boot_fit(FJ, D, mJ, B, seed + 100 * c + 4, nWorkers);
        end
        rows{end+1} = boot_rows(cats{c}, 'JM', 'Joint', FJ, BS); 
        fits(c).JM = FJ;
        fprintf('  JM eT = %.3f, eN = %.3f, eW = %.3f\n', FJ.eT, FJ.eN, FJ.eW);
    end

    % --- figure: observed and fitted catches
    if makeFigures
        plot_fit(cats{c}, cT, cN, fits(c), fullfile(outDir, ['Fig_' safe_name(cats{c}) '.png']));
    end
end
results = vertcat(rows{:});
disp(results);

%% 3. Write the results
readme = {
  'Results of two_step_depletion.m'
  sprintf('Created %s; %d transects; error model of the SM and JM: %s; B = %d bootstrap data sets; seed = %d', ...
      string(datetime('now', 'Format', 'yyyy-MM-dd HH:mm')), n, errModel, B, seed)
  ''
  'TM: separate least-squares fits (tooth, cod-end, pooled); 95% Wald interval on the natural scale, (J''J)^-1 * RSS/(n-2) with t(n-2); may pass 0 or 1.'
  'SM: separate maximum-likelihood fits with 0 <= e <= 1, D0 > 0; 95% interval = 2.5 and 97.5 percentiles of the parametric bootstrap.'
  'JM: joint fit of the tooth and cod-end catches; eW = eT + eN(1 - eT); 95% bootstrap interval as for the SM.'
  'D0: initial abundance per km2 (individuals or pieces).'
  'When the bootstrap lower limit of e (JM: eW) is below 1e-6, D0 has no finite upper limit (Inf).'
  'n.d.: e converged to 0 (depletion not detected), so no interval. n.e.: not estimable (no catch).'
  'AIC: Akaike information criterion of the fit (TM: Normal likelihood).'
  };
if strcmpi(category, 'all'), tag = 'all'; else, tag = safe_name(category); end
xlsOut = fullfile(outDir, ['results_' tag '.xlsx']);
if exist(xlsOut, 'file'), delete(xlsOut); end
writecell(readme, xlsOut, 'Sheet', 'README');
writetable(excel_inf(results), xlsOut, 'Sheet', 'Estimates');
save(fullfile(outDir, ['results_' tag '.mat']), 'results', 'fits');
fprintf('\nDone in %.1f min. Results: %s\n', toc(tAll) / 60, xlsOut);


%% ===================================================================
%% Fitting
%% ===================================================================
function F = fit_model(D, model)
% Maximum-likelihood fit of the separate or joint model, with 0 <= e <= 1
% and D0 > 0. The search runs on log D0 and logit e (multi-start
% Nelder-Mead); an efficiency at the upper edge is tested at exactly e = 1;
% a NegBin dispersion that runs to infinity is held at the Poisson limit.
isJoint = strcmp(model.type, 'joint');
isNB    = strcmp(model.err, 'negbin');
nE = 1 + isJoint; nS = 1 + isJoint; nR = nS * isNB;
iE = 1 + (1:nE); iR = 1 + nE + (1:nR);
if isJoint, y = {D.cT, D.cN}; else, y = {D.c}; end
n = numel(y{1});

F = struct('ok', false, 'type', model.type, 'err', model.err, 'note', '', ...
    'D0', NaN, 'e', NaN, 'eT', NaN, 'eN', NaN, 'eW', NaN, 'sigma', NaN(1, nS), ...
    'nll', NaN, 'k', 2 + isJoint + nS, 'AIC', NaN, 'phi', [], 'covWald', [], 'qWald', NaN, ...
    'atUpper', false(1, nE), 'atLower', false(1, nE), 'poisson', false(1, nR), 'mu', {{}});

% start values
tot = sum(cellfun(@sum, y));
cpa = max(tot, 0.5) / sum(D.A(:));            % catch per swept m^2 ~ e * D0
starts = [];
for eW = [0.05 0.15 0.3 0.5 0.7 0.9 0.97]
    for sc = [0.3 1 3]
        if isJoint
            pT = (sum(D.cT) + 0.5) / (tot + 1);
            eT = eW * pT; eN = (eW - eT) / max(1 - eT, 1e-3);
            starts(end+1, :) = [log(sc * cpa / eW), lg(eT), lg(eN)]; %#ok<AGROW>
        else
            starts(end+1, :) = [log(sc * cpa / eW), lg(eW)]; %#ok<AGROW>
        end
    end
end
if isJoint
    for eT = [0.1 0.5 0.9]
        for eN = [0.1 0.5 0.9]
            eW = eT + eN * (1 - eT);
            starts(end+1, :) = [log(cpa / eW), lg(eT), lg(eN)]; %#ok<AGROW>
        end
    end
end
if isNB, starts = [starts, log(2) * ones(size(starts, 1), nR)]; end

% search
obj = @(th) nll_model(th2phi(th, iE), D, model);
[th, fbest] = multistart(obj, starts);
if isempty(th) || ~isfinite(fbest), F.note = 'Fit failed.'; return; end
phi = th2phi(th, iE);
for k = 1:nE
    if th(iE(k)) > 9                            % upper edge: test e = 1 exactly
        free = setdiff(1:numel(th), iE(k));
        objF = @(x) nll_model(fix_phi(x, free, th, iE, iE(k)), D, model);
        [xb, fb] = multistart(objF, th(free));
        if fb <= fbest + 1e-8
            th(free) = xb; fbest = fb; phi = fix_phi(xb, free, th, iE, iE(k));
            F.atUpper(k) = true;
        end
    elseif th(iE(k)) < -9                       % e -> 0: not identified
        F.atLower(k) = true;
    end
end
for k = 1:nR                                     % Poisson limit
    if phi(iR(k)) >= 17, phi(iR(k)) = 18; F.poisson(k) = true; end
end
[fbest, mu] = nll_model(phi, D, model);

F.ok = true; F.phi = phi; F.nll = fbest; F.mu = mu; F.AIC = 2 * fbest + 2 * F.k;
F.D0 = phi(1);
if isJoint, F.eT = phi(2); F.eN = phi(3); F.eW = F.eT + F.eN * (1 - F.eT); else, F.e = phi(2); end
if ~isNB, F.sigma = cellfun(@(yy, mm) sqrt(sum((yy - mm).^2) / n), y, mu); end

% Wald covariance (used for the TM interval only)
if ~isJoint && ~isNB
    % published formula: (J'J)^-1 * RSS / (n - 2), t(n - 2)
    p0 = phi(1:2); Jr = zeros(n, 2);
    for q = 1:2
        dq = 1e-6 * max(abs(p0(q)), 1e-3);
        pp = p0; pp(q) = pp(q) + dq; pm = p0; pm(q) = pm(q) - dq;
        Jr(:, q) = (pp(2) * pp(1) * depl(D.A, pp(2)) - pm(2) * pm(1) * depl(D.A, pm(2))) / (2 * dq);
    end
    JJ = Jr' * Jr;
    if rcond(JJ) > 1e-14
        F.covWald = inv(JJ) * sum((D.c - mu{1}).^2) / (n - 2);
    else
        F.covWald = NaN(2);
    end
    F.qWald = tinv_(0.975, n - 2);
end
if any(F.atUpper), F.note = 'e at upper bound 1.'; end
if any(F.atLower), F.note = 'e converged to 0 (depletion not detected).'; end
end


function [nll, mu] = nll_model(phi, D, model)
% Negative log-likelihood. phi = [D0, e (, log r)] or [D0, eT, eN (, log rT, log rN)].
if strcmp(model.type, 'joint')
    eT = phi(2); eN = phi(3); eW = eT + eN * (1 - eT);
    S = depl(D.A, eW);
    mu = {eT * phi(1) * S, eN * (1 - eT) * phi(1) * S}; y = {D.cT, D.cN}; lr = phi(4:end);
else
    mu = {phi(2) * phi(1) * depl(D.A, phi(2))}; y = {D.c}; lr = phi(3:end);
end
nll = 0;
for s = 1:numel(y)
    if strcmp(model.err, 'normal')
        m = numel(y{s}); rss = sum((y{s} - mu{s}).^2);       % variance at its ML value
        nll = nll + 0.5 * m * log(2 * pi * max(rss, realmin) / m) + 0.5 * m;
    else
        nll = nll + nll_negbin(y{s}, mu{s}, lr(s));
    end
end
if ~isfinite(nll), nll = Inf; end
end


function v = nll_negbin(y, mu, logr)
% NB2 negative log-likelihood, Var = mu + mu^2/r; stable as r -> Inf.
if any(~isfinite(mu)) || any(mu <= 0), v = Inf; return; end
r = exp(min(logr, 18));
l1p = log1p(mu ./ r);
lp0 = zeros(size(y));
big = r > 1e4 * max(y, 1);
yb = y(big);
lp0(big) = yb .* (yb - 1) / (2 * r) - (yb - 1) .* yb .* (2 * yb - 1) / (12 * r^2);
ys = y(~big);
lp0(~big) = gammaln(ys + r) - gammaln(r) - ys * log(r);
v = -sum(lp0 - gammaln(y + 1) - r * l1p + y .* log(mu) - y .* l1p);
end


function S = depl(A, e)
% Depletion term S_i(e) = sum_j a_ij (1 - e)^(j-1).
S = A * ((1 - e) .^ (0:size(A, 2) - 1))';
end


%% ===================================================================
%% Bootstrap
%% ===================================================================
function BS = boot_fit(F, D, model, B, seed, nWorkers)
% Parametric bootstrap: B data sets simulated from the fitted model
% (NegBin, Poisson at the limit, or Normal with values below 0 set to 0),
% each refitted under the same constraints.
isJoint = strcmp(model.type, 'joint');
nE = 1 + isJoint; iE = 1 + (1:nE);
th0 = F.phi; th0(1) = log(F.phi(1));
e = min(max(F.phi(iE), 1e-6), 1 - 1e-6); th0(iE) = log(e ./ (1 - e));

prev = RandStream.setGlobalStream(RandStream('mt19937ar', 'Seed', seed));
Y = cell(1, numel(F.mu));
for s = 1:numel(F.mu)
    mu = repmat(F.mu{s}(:), 1, B);
    if strcmp(model.err, 'negbin')
        if F.poisson(s)
            Y{s} = poissrnd(mu);
        else
            r = exp(F.phi(1 + nE + s));
            Y{s} = nbinrnd(r, r ./ (r + mu));
        end
    else
        Y{s} = max(mu + F.sigma(s) * randn(size(mu)), 0);
    end
end
RandStream.setGlobalStream(prev);

A = D.A; YT = Y{1};
if isJoint, YN = Y{2}; else, YN = zeros(size(YT)); end
draws = NaN(B, 1 + nE + isJoint);
rf = @refit;
try
    parfor (b = 1:B, nWorkers)
        if isJoint
            Db = struct('cT', YT(:, b), 'cN', YN(:, b), 'A', A);
        else
            Db = struct('c', YT(:, b), 'A', A);
        end
        draws(b, :) = rf(Db, model, th0);
    end
catch err
    % some MATLAB versions cannot call a script's local functions on parallel workers
    fprintf('  (parallel bootstrap not available: %s; running serially)\n', err.message);
    for b = 1:B
        if isJoint
            Db = struct('cT', YT(:, b), 'cN', YN(:, b), 'A', A);
        else
            Db = struct('c', YT(:, b), 'A', A);
        end
        draws(b, :) = rf(Db, model, th0);
    end
end
if isJoint, names = {'D0', 'eT', 'eN', 'eW'}; else, names = {'D0', 'e'}; end
BS = struct('draws', draws, 'names', {names}, 'B', B);
end


function est = refit(D, model, th0)
% Fast refit of one bootstrap data set, started from the original estimate.
isJoint = strcmp(model.type, 'joint');
nE = 1 + isJoint; iE = 1 + (1:nE);
opt = optimset('MaxIter', 5000, 'MaxFunEvals', 5000, 'TolX', 1e-8, 'TolFun', 1e-10, 'Display', 'off');
th0 = th0(:)';
starts = [th0; th0; th0];
starts(2, iE) = starts(2, iE) - 1; starts(3, iE) = starts(3, iE) + 1;
obj = @(th) nll_model(th2phi(th, iE), D, model);
best = []; fbest = Inf;
for k = 1:3
    [x, fv] = fminsearch(obj, starts(k, :), opt);
    if isfinite(fv) && fv < fbest, best = x; fbest = fv; end
end
if isempty(best), est = NaN(1, 1 + nE + isJoint); return; end
phi = th2phi(best, iE);
for k = 1:nE
    if best(iE(k)) > 9
        free = setdiff(1:numel(best), iE(k));
        objF = @(x) nll_model(fix_phi(x, free, best, iE, iE(k)), D, model);
        [xb, fb] = fminsearch(objF, best(free), opt);
        if fb <= fbest + 1e-8, phi = fix_phi(xb, free, best, iE, iE(k)); end
    end
end
if isJoint
    est = [phi(1), phi(2), phi(3), phi(2) + phi(3) * (1 - phi(2))];
else
    est = [phi(1), phi(2)];
end
end


%% ===================================================================
%% Result tables
%% ===================================================================
function T = tm_rows(cat, fit, F)
% TM: estimate with the Wald interval on the natural scale.
if ~F.ok, T = empty_rows(cat, 'TM', fit, {'e', 'D0'}, F.note); return; end
C = F.covWald;
se = [sqrt(C(2, 2)); sqrt(C(1, 1))];
se(imag(se) ~= 0 | ~(real(se) > 0)) = NaN; se = real(se);
est = [F.e; F.D0];
lo = est - F.qWald * se; hi = est + F.qWald * se;
sc = [1; 1e6];                                    % D0 per m^2 -> per km^2
T = make_rows(cat, 'TM', fit, {'e'; 'D0'}, est .* sc, lo .* sc, hi .* sc, "Wald", F.AIC, string(F.note));
end


function T = boot_rows(cat, mdl, fit, F, BS)
% SM / JM: estimate with the bootstrap percentile interval.
if strcmp(F.type, 'joint'), pn = {'eT'; 'eN'; 'eW'; 'D0'}; est = [F.eT; F.eN; F.eW; F.D0];
else, pn = {'e'; 'D0'}; est = [F.e; F.D0]; end
if ~F.ok, T = empty_rows(cat, mdl, fit, pn', F.note); return; end
lo = NaN(numel(pn), 1); hi = NaN(numel(pn), 1);
note = string(F.note); how = "Bootstrap";
if isempty(BS)
    how = "n.d.";
else
    for q = 1:numel(pn)
        x = BS.draws(:, strcmp(BS.names, pn{q}));
        x = x(isfinite(x));
        pr = prct(x, [2.5 97.5]); lo(q) = pr(1); hi(q) = pr(2);
    end
    % lower limit of e (JM: eW) at 0: D0 has no finite upper limit
    iEw = find(strcmp(pn, 'eW') | strcmp(pn, 'e'));
    if lo(iEw) < 1e-6
        hi(strcmp(pn, 'D0')) = Inf;
        note = strtrim(note + " Interval of e reaches 0: D0 unbounded above.");
    end
end
isD0 = strcmp(pn, 'D0'); sc = ones(numel(pn), 1); sc(isD0) = 1e6;
T = make_rows(cat, mdl, fit, pn, est .* sc, lo .* sc, hi .* sc, how, F.AIC, note);
end


function T = empty_rows(cat, mdl, fit, pn, note)
pn = pn(:); m = numel(pn);
T = make_rows(cat, mdl, fit, pn, NaN(m, 1), NaN(m, 1), NaN(m, 1), "n.e.", NaN, string(note));
end


function T = make_rows(cat, mdl, fit, pn, est, lo, hi, how, aic, note)
m = numel(pn);
unit = repmat("-", m, 1); unit(strcmp(pn, 'D0')) = "per km2";
T = table(repmat(string(cat), m, 1), repmat(string(mdl), m, 1), repmat(string(fit), m, 1), ...
    string(pn), unit, est, lo, hi, repmat(string(how), m, 1), repmat(aic, m, 1), repmat(note, m, 1), ...
    'VariableNames', {'Category', 'Model', 'Fit', 'Parameter', 'Unit', 'Estimate', ...
    'Lower 95%', 'Upper 95%', 'Interval', 'AIC', 'Note'});
end


function T = excel_inf(T)
% Excel has no infinity: write Inf as the text "Inf".
for v = 1:width(T)
    x = T.(v);
    if isnumeric(x) && any(isinf(x))
        cc = num2cell(x); cc(isinf(x)) = {'Inf'}; cc(isnan(x)) = {[]};
        T.(v) = cc;
    end
end
end


%% ===================================================================
%% Figure
%% ===================================================================
function plot_fit(cat, cT, cN, fits, file)
fig = figure('Color', 'w', 'Position', [100 100 760 300], 'Visible', 'off');
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, cat, 'FontWeight', 'normal', 'Interpreter', 'none');
obs = {cT, cN}; ttl = {'Tooth bars', 'Cod-end'};
x = (1:numel(cT))';
for s = 1:2
    ax = nexttile(tl); hold(ax, 'on'); box(ax, 'off');
    plot(ax, x, obs{s}, 'o', 'MarkerSize', 4, 'Color', [0.4 0.4 0.4], 'DisplayName', 'Observed');
    if numel(fits.SM) >= s && ~isempty(fits.SM{s}) && fits.SM{s}.ok
        plot(ax, x, fits.SM{s}.mu{1}, '--', 'Color', [0.165 0.471 0.839], 'LineWidth', 1.2, 'DisplayName', 'SM');
    end
    if ~isempty(fits.JM) && fits.JM.ok
        plot(ax, x, fits.JM.mu{s}, '-', 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2, 'DisplayName', 'JM');
    end
    title(ax, ttl{s}, 'FontWeight', 'normal'); xlabel(ax, 'Transect'); ylabel(ax, 'Catch');
    set(ax, 'TickDir', 'out', 'FontSize', 9);
    if s == 2, legend(ax, 'Box', 'off', 'Location', 'northeast'); end
end
exportgraphics(fig, file, 'Resolution', 300);
close(fig);
end


%% ===================================================================
%% Small helpers
%% ===================================================================
function phi = th2phi(th, iE)
phi = th;
phi(1) = exp(min(max(th(1), -700), 700));
phi(iE) = 1 ./ (1 + exp(-th(iE)));
end

function phi = fix_phi(x, free, th, iE, kFix)
t = th; t(free) = x;
phi = th2phi(t, iE); phi(kFix) = 1;
end

function x = lg(e)
e = min(max(e, 1e-3), 1 - 1e-3);
x = log(e / (1 - e));
end

function [xbest, fbest] = multistart(f, starts)
opt = optimset('MaxIter', 20000, 'MaxFunEvals', 20000, 'TolX', 1e-10, 'TolFun', 1e-12, 'Display', 'off');
xbest = []; fbest = Inf;
for k = 1:size(starts, 1)
    try
        [x, fv] = fminsearch(f, starts(k, :), opt);
        if isfinite(fv) && fv < fbest, xbest = x; fbest = fv; end
    catch
    end
end
if isempty(xbest), return; end
for it = 1:5
    [x, fv] = fminsearch(f, xbest, opt);
    if fv < fbest - 1e-10, xbest = x; fbest = fv; else, break; end
end
end

function q = tinv_(p, v)
% Student t quantile without the toolbox.
b = betaincinv(2 * (1 - p), v / 2, 0.5);
q = sqrt(v * (1 - b) / b);
end

function q = prct(x, p)
x = sort(x(:)); n = numel(x);
if n == 0, q = NaN(size(p)); return; end
pos = 1 + (n - 1) * p(:)' / 100; a = floor(pos); b = ceil(pos);
q = x(a)' + (pos - a) .* (x(b)' - x(a)');
end

function s = safe_name(s)
s = regexprep(s, '[^A-Za-z0-9]+', '_');
s = regexprep(s, '^_|_$', '');
end
